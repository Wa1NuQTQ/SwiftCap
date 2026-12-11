from contextlib import chdir, contextmanager
from pathlib import Path
import sys

import numpy as np
import nvdiffrast.torch as dr
import roma
import torch
from torch.nn import functional as F
from torchvision.transforms.functional import normalize
import yaml

from .. import ASSETS


class PretrainedPrior:
    THIRD_PARTY = Path(__file__).resolve().parents[2] / "ThirdParty"
    PHOTO_SIZE = 512

    def __init__(self, device, dtype):
        self.device = torch.device(device)
        self.dtype = dtype

    @staticmethod
    @contextmanager
    def import_from(paths):
        original = sys.path.copy()
        try:
            sys.path[:0] = [str(path) for path in paths]
            yield
        finally:
            sys.path[:] = original

    def load_weights(self, model, path, skip_prefixes=()):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = {name: value for name, value in state.items() if not name.startswith(skip_prefixes)}
        model.load_state_dict(state)
        return model.eval().to(self.device)

    def autocast(self):
        return torch.autocast(
            self.device.type,
            dtype=self.dtype,
            enabled=self.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16),
        )


class VGGT(PretrainedPrior):
    ROOT = PretrainedPrior.THIRD_PARTY / "vggt"
    INPUT_SIZE = 518
    SKIN_VERTEX_COUNT = 3059

    def __init__(self, device, dtype):
        super().__init__(device, dtype)
        with self.import_from([self.ROOT]):
            from vggt.models.vggt import VGGT as VGGTModel
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self.decode_cameras = pose_encoding_to_extri_intri
        self.model = self.load_weights(
            VGGTModel(enable_depth=False, enable_track=False),
            self.ROOT / "model.pt",
            skip_prefixes=("depth_head.", "track_head."),
        )

        vertices = np.load(ASSETS / "template_vertices.npy")[:self.SKIN_VERTEX_COUNT]
        uv = np.load(ASSETS / "template_vertex_uv.npy")[:self.SKIN_VERTEX_COUNT]
        anchors = (vertices[:, 1] > -0.025) & (vertices[:, 2] > 0)
        self.flame_anchors = torch.from_numpy(vertices[anchors]).to(self.device)
        anchor_uv = torch.from_numpy(uv[anchors]).to(self.device)
        self.anchor_uv_grid = (2 * anchor_uv - 1)[None, :, None]

    @classmethod
    def resize_intrinsics(cls, intrinsics):
        scale = cls.PHOTO_SIZE / cls.INPUT_SIZE
        resized = intrinsics.clone()
        resized[:, :2, :2] *= scale
        resized[:, :2, 2] = (intrinsics[:, :2, 2] + 0.5) * scale - 0.5
        return resized

    @classmethod
    def rays_from_matrix(cls, pixel_to_direction):
        axis = torch.arange(cls.PHOTO_SIZE, device=pixel_to_direction.device, dtype=pixel_to_direction.dtype)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        pixels = torch.stack((x, y, torch.ones_like(x)))
        directions = torch.einsum("vij,jhw->vihw", pixel_to_direction, pixels)
        return F.normalize(directions, dim=1)

    def sample_flame_anchors(self, points, face_mask, coordinates):
        uv_valid = coordinates.ne(0).any(dim=1, keepdim=True)
        xy_and_valid = torch.cat((coordinates, uv_valid.float()), dim=1)
        anchor_grid = self.anchor_uv_grid.expand(len(points), -1, -1, -1)
        uv_samples = F.grid_sample(xy_and_valid, anchor_grid, align_corners=False)

        photo_xy = uv_samples[:, :2].movedim(1, -1)
        photo_grid = 2 * photo_xy - 1 + 1 / self.PHOTO_SIZE
        last_pixel = (self.PHOTO_SIZE - 1) / self.PHOTO_SIZE
        inside = ((photo_xy >= 0) & (photo_xy <= last_pixel)).all(dim=-1)
        foreground = F.grid_sample(face_mask.float(), photo_grid, mode="nearest", align_corners=False)
        anchor_xyz = F.grid_sample(points, photo_grid, align_corners=False)

        has_rdf = uv_samples[:, 2] >= 1 - 1e-6
        valid = has_rdf & inside & foreground[:, 0].bool()
        return anchor_xyz.squeeze(-1).transpose(1, 2), valid.squeeze(-1)

    def infer_geometry(self, images):
        input_size = (self.INPUT_SIZE, self.INPUT_SIZE)
        resized = F.interpolate(images, input_size, mode="bicubic", align_corners=False).clamp_(0, 1)
        with self.autocast():
            predictions = self.model(resized)

        extrinsics, intrinsics = self.decode_cameras(
            predictions["pose_enc"].float(), input_size
        )
        extrinsics, intrinsics = extrinsics[0], intrinsics[0]
        points = predictions["world_points"][0].permute(0, 3, 1, 2).float()
        points = F.interpolate(
            points,
            (self.PHOTO_SIZE, self.PHOTO_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        intrinsics = self.resize_intrinsics(intrinsics)
        return points, intrinsics, extrinsics

    @staticmethod
    def fit_similarity(source, target):
        rotation, translation, scale = roma.rigid_points_registration(
            source, target, compute_scaling=True
        )
        return scale, rotation.T, translation

    @classmethod
    def fit_anchor_similarity(cls, source, target):
        scale, rotation, translation = cls.fit_similarity(source, target)
        residual = (scale * (source @ rotation) + translation - target).norm(dim=1)
        keep = residual <= residual.quantile(0.8)
        return cls.fit_similarity(source[keep], target[keep])

    def align_to_flame(self, points, intrinsics, extrinsics, face_mask, coordinates):
        xyz, valid = self.sample_flame_anchors(points, face_mask, coordinates)
        view_count = valid.sum(dim=0)
        xyz_sum = xyz.masked_fill(~valid[..., None], 0).sum(dim=0)
        observed = view_count > 0
        mean_xyz = xyz_sum[observed] / view_count[observed, None]
        scale, rotation, translation = self.fit_anchor_similarity(mean_xyz, self.flame_anchors[observed])

        flame_points = scale * torch.einsum("vchw,cd->vdhw", points, rotation)
        flame_points = flame_points + translation[None, :, None, None]
        camera_to_world = extrinsics[:, :3, :3].transpose(1, 2)
        pixel_to_flame = rotation.T @ camera_to_world @ torch.linalg.inv(intrinsics)
        rays = self.rays_from_matrix(pixel_to_flame)
        return flame_points.masked_fill(~face_mask, 0), rays.masked_fill(~face_mask, 0)

    @torch.no_grad()
    def __call__(self, images, face_mask, coordinates):
        points, intrinsics, extrinsics = self.infer_geometry(images)
        return self.align_to_flame(points, intrinsics, extrinsics, face_mask, coordinates)


class RealDenseFace(PretrainedPrior):
    ROOT = PretrainedPrior.THIRD_PARTY / "RealDenseFace"
    VISIBILITY_DEPTH_TOLERANCE = 0.1  # RDF threshold after per-view depth normalization.

    def __init__(self, device, dtype):
        super().__init__(device, dtype)
        uv_valid = torch.from_numpy(np.load(ASSETS / "uv_valid_512.npy"))
        labels = torch.from_numpy(np.load(ASSETS / "template_parse.npy"))[None, None]
        parts = self.part_masks(labels, labels != 0)
        uv_parts = F.max_pool2d(parts, 2)[0].bool() & uv_valid
        self.uv_parts = uv_parts.to(self.device)

        self.context = dr.RasterizeCudaContext(device=self.device)
        with np.load(self.ROOT / "weights/flame/flame_assets.npz") as flame:
            self.faces = torch.from_numpy(flame["faces"]).to(self.device)
            vertex_uv = torch.from_numpy(flame["vertex_uvs"]).to(self.device)
        self.vertex_uv = (2 * vertex_uv - 1)[None, :, None]
        with self.import_from([self.ROOT / "models"]):
            from realdenseface import RealDenseFace as RealDenseFaceModel

        config = yaml.safe_load((self.ROOT / "configs/model/vitb.yaml").read_text())
        self.scale_coord = config["scale_coord"]
        self.scale_depth = config["scale_depth"]
        self.model = self.load_weights(
            RealDenseFaceModel(**config),
            self.ROOT / "weights/realdenseface/vitb.pth",
        )
        self.model.build_inference_cache()

    @staticmethod
    def part_masks(labels, mask):
        right_eye = labels == 4
        left_eye = labels == 5
        skin = ~(right_eye | left_eye)
        parts = torch.cat((skin, right_eye, left_eye), dim=1)
        return (parts & mask).float()

    def visible_uv(self, coords, depth):
        vertex_grid = self.vertex_uv.expand(len(coords), -1, -1, -1)
        xy_depth = torch.cat((coords, depth), dim=1)
        projected = F.grid_sample(xy_depth, vertex_grid, align_corners=False)
        vertices = projected.squeeze(-1).transpose(1, 2)

        vertex_depth = vertices[..., 2:]
        near, far = vertex_depth.aminmax(dim=1, keepdim=True)
        depth_range = (far - near).clamp_min(1e-8)
        normalized_z = (vertex_depth - near) / depth_range
        clip = torch.cat((vertices[..., :2], normalized_z, torch.ones_like(normalized_z)), dim=-1)
        raster, _ = dr.rasterize(self.context, clip, self.faces, resolution=coords.shape[-2:])
        covered = raster[..., 3] > 0
        z_buffer = ((raster[..., 2] + 1) * covered)[:, None]

        edge_depth = F.max_pool2d(z_buffer, kernel_size=3, stride=1, padding=1)
        z_buffer = torch.where(covered[:, None], z_buffer, edge_depth)
        photo_grid = coords.movedim(1, -1)
        front_depth = F.grid_sample(z_buffer, photo_grid, mode="nearest", align_corners=True)[:, 0]
        texel_depth = (depth[:, 0] - near) / depth_range + 1
        depth_error = (front_depth - texel_depth).abs()
        return (front_depth > 0) & (depth_error <= self.VISIBILITY_DEPTH_TOLERANCE)

    @torch.no_grad()
    def __call__(self, normalized_images, input_parse, input_mask):
        with self.autocast():
            rdf_xy, _, depth, _ = self.model(normalized_images)
        rdf_xy = rdf_xy.float() / self.scale_coord
        depth = depth.float() / self.scale_depth
        visible = self.visible_uv(rdf_xy, depth).flip(dims=(-2,))
        coords = (rdf_xy * 0.5 + 0.5).flip(dims=(-2,))
        photo_xy = coords.movedim(1, -1)
        photo_grid = 2 * photo_xy - 1 + 1 / self.PHOTO_SIZE
        last_pixel = (self.PHOTO_SIZE - 1) / self.PHOTO_SIZE
        inside = ((photo_xy >= 0) & (photo_xy <= last_pixel)).all(dim=-1)
        parts = self.part_masks(input_parse, input_mask)
        support = F.grid_sample(parts, photo_grid, align_corners=False)
        same_part = (support * self.uv_parts).sum(dim=1) >= 0.99
        valid = visible & inside & same_part
        return coords.masked_fill(~valid[:, None], 0)


class OpenDelight(PretrainedPrior):
    ROOT = PretrainedPrior.THIRD_PARTY / "OpenDelight"

    def __init__(self, device, dtype):
        super().__init__(device, dtype)
        with chdir(self.ROOT), self.import_from([self.ROOT, self.ROOT / "model"]):
            from delight_base_net import DelightBaseModel
            from detail_enhance_unet import UNet_Enhancer

            config = yaml.safe_load(
                (self.ROOT / "config/delight_base_network.yaml").read_text()
            )
            base = DelightBaseModel(
                enc_cfg=config["encoder"],
                dec_cfg=config["decoder"],
                device=self.device,
            )
            enhancer = UNet_Enhancer(
                n_channels=6,
                n_classes=3,
                output_confidence=False,
                output_shadow_mask=False,
            )
        weights = self.ROOT / "pretrained/opendelight"
        self.model = self.load_weights(base, weights / "base_delight_network.pth")
        self.enhancer = self.load_weights(enhancer, weights / "unet_enhancer.pth")

    @torch.no_grad()
    def __call__(self, images, face_mask):
        views = []
        with self.autocast():
            # Each view is independent. Process two at a time to limit decoder memory.
            for rgb, mask in zip(images.split(2), face_mask.split(2), strict=True):
                rgb = rgb * mask
                source = torch.zeros(len(rgb), device=rgb.device, dtype=torch.long)
                base = self.model(rgb, source)
                diffuse = self.enhancer(torch.cat((base, rgb), dim=1))["diffuse"]
                views.append(diffuse.float() * mask)
        return torch.cat(views)


class PretrainedPriors:
    def __init__(self, device="cuda:0", dtype=torch.bfloat16):
        self.device = torch.device(device)
        self.realdenseface = RealDenseFace(self.device, dtype)
        self.vggt = VGGT(self.device, dtype)
        self.opendelight = OpenDelight(self.device, torch.float32)

    @torch.no_grad()
    def __call__(self, images, input_parse, input_mask):
        images = torch.as_tensor(images, device=self.device, dtype=torch.float32)
        images = images.movedim(-1, 1) / 255
        input_parse = torch.as_tensor(input_parse, device=self.device)
        input_mask = torch.as_tensor(input_mask, device=self.device)
        # 只有 RDF 需要 ImageNet 标准化，另外两个模型接收 [0, 1] RGB。
        normalized = normalize(images, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        uv_to_photo = self.realdenseface(normalized, input_parse, input_mask)
        points, rays = self.vggt(images, input_mask, uv_to_photo)
        diffuse_images = self.opendelight(images, input_mask)

        return {
            "input_rgb": diffuse_images,
            "input_xyz": points,
            "input_cameraRay": rays,
            "input_parse": input_parse.float() / 9,
            "input_mask": input_mask,
            "input_uv": uv_to_photo,
        }
