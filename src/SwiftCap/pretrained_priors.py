from contextlib import chdir, contextmanager
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from .coordinates import PhotoGrid, UVAtlas


class PretrainedPrior:
    THIRD_PARTY = Path(__file__).resolve().parents[2] / "ThirdParty"
    PHOTO_SIZE = PhotoGrid.SIZE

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
        if skip_prefixes:
            for name in tuple(state):
                if name.startswith(skip_prefixes):
                    del state[name]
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

        assets = UVAtlas.ASSETS
        skin_count = np.load(assets / "flame_skin_faces.npy").max() + 1
        indices = np.load(assets / "export_indices.npy")[:skin_count]
        vertices = np.load(assets / "template_vertices.npy")[indices]
        uv = np.load(assets / "export_uv.npy")[:skin_count]
        # Use front facial skin above the mouth to reduce expression-dependent motion.
        anchors = (vertices[:, 1] > -0.025) & (vertices[:, 2] > 0)
        self.flame_anchors = torch.as_tensor(
            vertices[anchors], dtype=torch.float32, device=self.device
        )
        uv = torch.as_tensor(uv[anchors], dtype=torch.float32, device=self.device)
        self.anchor_uv_grid = (2 * uv - 1)[None, :, None]

    @classmethod
    def resize_intrinsics(cls, intrinsics):
        scale = cls.PHOTO_SIZE / cls.INPUT_SIZE
        resized = intrinsics.clone()
        resized[:, :2, :2] *= scale
        resized[:, :2, 2] = (intrinsics[:, :2, 2] + 0.5) * scale - 0.5
        return resized

    @classmethod
    def build_camera_rays(cls, intrinsics, extrinsics):
        pixels = torch.arange(
            cls.PHOTO_SIZE, device=intrinsics.device, dtype=intrinsics.dtype
        )
        y, x = torch.meshgrid(pixels, pixels, indexing="ij")
        fx, fy = intrinsics[:, 0, 0, None, None], intrinsics[:, 1, 1, None, None]
        cx, cy = intrinsics[:, 0, 2, None, None], intrinsics[:, 1, 2, None, None]
        dx, dy = (x - cx) / fx, (y - cy) / fy
        directions = torch.stack((dx, dy, torch.ones_like(dx)), dim=1)

        rotation = extrinsics[:, :3, :3]
        return F.normalize(torch.einsum("vcd,vchw->vdhw", rotation, directions), dim=1)

    def sample_flame_anchors(self, points, face_mask, coordinates):
        uv_valid = coordinates.ne(0).any(dim=1, keepdim=True)
        uv_samples = PhotoGrid.sample(
            torch.cat((coordinates, uv_valid.float()), dim=1),
            self.anchor_uv_grid.expand(len(points), -1, -1, -1),
        )
        photo_xy = uv_samples[:, :2].movedim(1, -1)
        photo_grid = PhotoGrid.from_xy(photo_xy)
        # Interpolation must not mix valid photo coordinates with masked-out atlas texels.
        valid = (uv_samples[:, 2] >= 1 - 1e-6) & PhotoGrid.face_support(
            face_mask, photo_xy, photo_grid
        )
        xyz = PhotoGrid.sample(points, photo_grid)[..., 0].transpose(1, 2)
        return xyz, valid[..., 0]

    @staticmethod
    def fit_similarity(source, target):
        source_center, target_center = source.mean(dim=0), target.mean(dim=0)
        source_offsets = source - source_center
        target_offsets = target - target_center
        u, singular_values, vh = torch.linalg.svd(source_offsets.T @ target_offsets)
        # Constrain Umeyama's row-vector rotation to preserve handedness.
        signs = torch.ones_like(singular_values)
        signs[-1] = torch.linalg.det(u @ vh).sign()
        rotation = (u * signs) @ vh
        scale = (singular_values * signs).sum() / source_offsets.square().sum()
        translation = target_center - scale * (source_center @ rotation)
        return scale, rotation, translation

    def align_to_flame(self, points, rays, face_mask, coordinates):
        """Fit one similarity transform using visible anchors from all views."""
        xyz, valid = self.sample_flame_anchors(points, face_mask, coordinates)
        # Average across views first so each visible template vertex has equal weight.
        count = valid.sum(dim=0)
        observed = xyz.masked_fill(~valid[..., None], 0).sum(dim=0) / count.clamp_min(1)[:, None]
        covered = count > 0
        if covered.sum() < 3:
            raise ValueError("VGGT alignment requires at least three visible FLAME anchors")
        scale, rotation, translation = self.fit_similarity(
            observed[covered], self.flame_anchors[covered]
        )

        points = scale * torch.einsum("vchw,cd->vdhw", points, rotation)
        points = points + translation[None, :, None, None]
        rays = torch.einsum("vchw,cd->vdhw", rays, rotation)
        return points.masked_fill(~face_mask, 0), rays.masked_fill(~face_mask, 0)

    def infer_geometry(self, images):
        input_size = (self.INPUT_SIZE, self.INPUT_SIZE)
        resized = F.interpolate(
            images,
            input_size,
            mode="bicubic",
            align_corners=False,
        ).clamp_(0, 1)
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
        rays = self.build_camera_rays(intrinsics, extrinsics)
        return points, rays

    @torch.no_grad()
    def __call__(self, images, face_mask, coordinates):
        points, rays = self.infer_geometry(images)
        points, rays = self.align_to_flame(points, rays, face_mask, coordinates)
        return {"world_points": points, "camera_rays": rays}


class RealDenseFace(PretrainedPrior):
    ROOT = PretrainedPrior.THIRD_PARTY / "RealDenseFace"
    VALID_MASK = UVAtlas.VALID_MASK
    VISIBILITY_DEPTH_TOLERANCE = 0.1  # RDF threshold after per-view depth normalization.

    def __init__(self, device, dtype):
        super().__init__(device, dtype)
        self.uv_valid = UVAtlas.load_valid(self.VALID_MASK).to(self.device)
        with np.load(self.ROOT / "weights/flame/flame_assets.npz") as flame:
            vertex_uv = torch.as_tensor(flame["vertex_uvs"], device=self.device)
            self.vertex_uv = (2 * vertex_uv - 1)[None, :, None]
            self.faces = torch.as_tensor(flame["faces"], dtype=torch.long, device=self.device)
        with self.import_from([self.ROOT / "models"]):
            from realdenseface import RealDenseFace as RealDenseFaceModel

        config = yaml.safe_load((self.ROOT / "configs/model/vitb.yaml").read_text())
        config["dino_pretrained"] = False
        self.scale_coord = config["scale_coord"]
        self.model = self.load_weights(
            RealDenseFaceModel(**config),
            self.ROOT / "weights/realdenseface/vitb.pth",
        )
        self.model.build_inference_cache()

    def rasterize_depth(self, vertices):
        """Rasterize projected FLAME triangles, with zero for uncovered pixels."""
        triangles = vertices[self.faces]
        xy = (triangles[..., :2] + 1) * (self.PHOTO_SIZE / 2) - 0.5
        lower = xy.amin(dim=1).ceil().long().clamp_min(0)
        upper = xy.amax(dim=1).floor().long().clamp_max(self.PHOTO_SIZE - 1)
        sizes = upper - lower + 1

        a, b, c = xy.unbind(dim=1)
        ab, ac = b - a, c - a
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        rasterizable = (area != 0) & (sizes > 0).all(dim=1)
        triangles = triangles[rasterizable]
        a, ab, ac = a[rasterizable], ab[rasterizable], ac[rasterizable]
        area = area[rasterizable]
        x_start, y_start = lower[rasterizable].unbind(dim=1)
        width, height = sizes[rasterizable].unbind(dim=1)

        # Enumerate only the pixels in each triangle's on-screen bounding box.
        counts = width * height
        triangle_ids = torch.repeat_interleave(counts)
        box_starts = counts.cumsum(0) - counts
        offsets = torch.arange(len(triangle_ids), device=vertices.device) - box_starts[triangle_ids]
        widths = width[triangle_ids]
        x = x_start[triangle_ids] + offsets % widths
        y = y_start[triangle_ids] + offsets // widths

        dx, dy = x - a[triangle_ids, 0], y - a[triangle_ids, 1]
        ab, ac, area = ab[triangle_ids], ac[triangle_ids], area[triangle_ids]
        weight_b = (dx * ac[:, 1] - dy * ac[:, 0]) / area
        weight_c = (ab[:, 0] * dy - ab[:, 1] * dx) / area
        inside = (weight_b >= 0) & (weight_c >= 0) & (weight_b + weight_c <= 1)

        z_a, z_b, z_c = triangles[triangle_ids[inside], :, 2].unbind(dim=1)
        depth = z_a + weight_b[inside] * (z_b - z_a) + weight_c[inside] * (z_c - z_a)
        pixels = (y * self.PHOTO_SIZE + x)[inside]
        z_buffer = vertices.new_zeros((self.PHOTO_SIZE ** 2,))
        z_buffer.scatter_reduce_(0, pixels, depth + 1, reduce="amin", include_self=False)
        return z_buffer.view(self.PHOTO_SIZE, self.PHOTO_SIZE)

    def visible_uv(self, coords, depth):
        # Work in RDF's native UV orientation and normalized photo coordinates.
        vertex_grid = self.vertex_uv.expand(len(coords), -1, -1, -1)
        vertices = F.grid_sample(
            torch.cat((coords, depth), dim=1), vertex_grid, align_corners=False
        )[..., 0].transpose(1, 2)
        vertex_depth = vertices[..., 2:]
        near, far = vertex_depth.aminmax(dim=1, keepdim=True)
        depth_range = (far - near).clamp_min(1e-8)
        vertices = torch.cat((vertices[..., :2], (vertex_depth - near) / depth_range), dim=-1)
        z_buffer = torch.stack([self.rasterize_depth(view) for view in vertices])[:, None]

        # As in RDF, fill only empty silhouette pixels from the 3×3 neighborhood.
        edge_depth = F.max_pool2d(z_buffer, kernel_size=3, stride=1, padding=1)
        z_buffer = torch.where(z_buffer > 0, z_buffer, edge_depth)
        front = F.grid_sample(
            z_buffer, coords.movedim(1, -1), mode="nearest", align_corners=True
        )[:, 0]
        expected = (depth[:, 0] - near) / depth_range + 1
        return (front > 0) & ((front - expected).abs() <= self.VISIBILITY_DEPTH_TOLERANCE)

    @torch.no_grad()
    def __call__(self, normalized_images, face_mask):
        with self.autocast():
            coords, _, depth, _ = self.model(normalized_images)
        coords = coords.float() / self.scale_coord
        visible = self.visible_uv(coords, depth.float()).flip((1,))
        coords = (coords * 0.5 + 0.5).flip((2,))
        photo_xy = coords.movedim(1, -1)
        valid = self.uv_valid & visible & PhotoGrid.face_support(
            face_mask, photo_xy, PhotoGrid.from_xy(photo_xy)
        )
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
        images = images * face_mask
        source = torch.zeros(len(images), device=images.device, dtype=torch.long)
        with self.autocast():
            base = self.model(images, source)
            diffuse = self.enhancer(torch.cat((base, images), dim=1))["diffuse"]
        return diffuse.float() * face_mask


class PretrainedPriors:
    """Compute frozen photo and UV priors for one ordered capture."""

    def __init__(self, device, dtype):
        self.device = torch.device(device)
        self.vggt = VGGT(device=self.device, dtype=dtype)
        self.realdenseface = RealDenseFace(device=self.device, dtype=dtype)
        self.opendelight = OpenDelight(device=self.device, dtype=dtype)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[
            None, :, None, None
        ]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[
            None, :, None, None
        ]

    @torch.no_grad()
    def __call__(self, images, face_mask):
        images = torch.as_tensor(images, device=self.device, dtype=torch.float32)
        images = images.movedim(-1, 1) / 255
        face_mask = torch.as_tensor(face_mask, device=self.device, dtype=torch.bool)
        face_mask = face_mask.movedim(-1, 1)
        normalized = (images - self.mean) / self.std
        coordinates = self.realdenseface(normalized, face_mask)
        return {
            **self.vggt(images, face_mask, coordinates),
            "diffuse_images": self.opendelight(images, face_mask),
            "face_mask": face_mask,
            "canonical_coordinates": coordinates,
        }
