import numpy as np
import torch
from torch.nn import functional as F
import lpips

from .. import ASSETS
from .renderer import DiffuseRenderer


class GeometryLosses:
    def __init__(self, weights, faces, atlas_valid):
        self.weights = weights
        self.atlas_valid = atlas_valid

        edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges = torch.cat((edges, edges.flip(1))).unique(dim=0)
        self.centers, self.neighbors = edges.long().T
        self.degree = self.centers.bincount()[:, None]

    def __call__(self, xyz, vertices, sample):
        target_vertices = sample["target_vertices"]
        xyz_loss = self.xyz_loss(xyz, sample["target_xyz"])
        vertex_loss = self.vertex_loss(vertices, target_vertices)
        laplacian_loss = self.laplacian_loss(vertices, target_vertices)
        return (
            self.weights["xyz"] * xyz_loss
            + self.weights["vertex"] * vertex_loss
            + self.weights["laplacian"] * laplacian_loss
        )

    def xyz_loss(self, xyz, target_xyz):
        difference = xyz[:, self.atlas_valid] - target_xyz[:, self.atlas_valid]
        return difference.square().sum(dim=0).mean()

    @staticmethod
    def vertex_loss(vertices, target_vertices):
        difference = vertices - target_vertices
        return difference.square().sum(dim=1).mean()

    def laplacian_loss(self, vertices, target_vertices):
        error = vertices - target_vertices
        neighbor_sum = torch.zeros_like(error)
        neighbor_sum.index_add_(0, self.centers, error[self.neighbors])
        laplacian = error - neighbor_sum / self.degree
        return laplacian.abs().sum(dim=1).mean()


class PhotoLoss:
    def __init__(self, device, weights, renderer):
        self.weights = weights
        self.renderer = renderer
        self.perceptual = lpips.LPIPS(net="vgg", verbose=False).to(device)
        self.perceptual.eval().requires_grad_(False)

    def __call__(self, vertices, diffuse, sample):
        cameras = (
            sample["flame_to_world_mm"],
            sample["crop_intrinsics"],
            sample["world_to_camera_mm"],
        )
        gt_mesh_visible = self.renderer.visibility(sample["target_vertices"], *cameras)
        valid = gt_mesh_visible & sample["input_mask"]

        gradient_scale = self.weights["photo_vertex_gradient"]
        render_vertices = torch.lerp(vertices.detach(), vertices, gradient_scale)
        rendered = self.renderer(render_vertices, diffuse, *cameras)
        rendered = rendered.masked_fill(~valid, 0)
        photo = sample["input_rgb"].masked_fill(~valid, 0)
        pixels_per_view = valid.sum(dim=(1, 2, 3))

        l1 = self.l1_loss(rendered, photo, pixels_per_view)
        perceptual = self.lpips_loss(rendered, photo, pixels_per_view)
        return self.weights["photo_l1"] * l1 + self.weights["lpips"] * perceptual

    @staticmethod
    def l1_loss(rendered, photo, pixels_per_view):
        total_error = F.l1_loss(rendered, photo, reduction="sum")
        valid_values = pixels_per_view.sum() * rendered.size(1)
        return total_error / valid_values.clamp_min(1)

    def lpips_loss(self, rendered, photo, pixels_per_view):
        distances = []
        for prediction, target in zip(rendered.split(4), photo.split(4)):
            distances.append(self.perceptual(prediction, target, normalize=True))
        valid_views = (pixels_per_view > 0).sum()
        return torch.cat(distances).sum() / valid_views.clamp_min(1)


class TrainingLosses:
    def __init__(self, weights, device):
        self.atlas_valid = torch.from_numpy(np.load(ASSETS / "uv_valid_1024.npy")).to(device)
        self.renderer = DiffuseRenderer(device, self.atlas_valid)
        self.geometry_loss = GeometryLosses(weights, self.renderer.faces, self.atlas_valid)
        self.photo_loss = PhotoLoss(device, weights, self.renderer)

    def __call__(self, prediction, sample):
        xyz, vertices, diffuse = prediction
        vertices = vertices.squeeze(0)
        geometry_loss = self.geometry_loss(xyz.squeeze(0), vertices, sample)
        photo_loss = self.photo_loss(vertices, diffuse.squeeze(0), sample)
        return geometry_loss, photo_loss
