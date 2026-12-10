import numpy as np
import torch
from torch.nn import functional as F
import lpips

from .. import ASSETS
from .renderer import DiffuseRenderer


class GeometryLosses:
    def __init__(self, weights):
        self.weights = weights

    def __call__(self, xyz, target_xyz, atlas_valid, vertices, target_vertices):
        xyz_loss = self.xyz_loss(xyz, target_xyz, atlas_valid)
        vertex_loss = self.vertex_loss(vertices, target_vertices)
        return self.weights["xyz"] * xyz_loss + self.weights["vertex"] * vertex_loss

    @staticmethod
    def xyz_loss(xyz, target_xyz, atlas_valid):
        difference = xyz[:, atlas_valid] - target_xyz[:, atlas_valid]
        return difference.square().sum(dim=0).mean()

    @staticmethod
    def vertex_loss(vertices, target_vertices):
        difference = vertices - target_vertices
        return difference.square().sum(dim=1).mean()


class PhotoLoss:
    def __init__(self, device, weights):
        self.weights = weights
        self.perceptual = lpips.LPIPS(net="vgg", verbose=False).to(device)
        self.perceptual.eval().requires_grad_(False)

    def __call__(self, rendered, mesh_visible, sample):
        valid = mesh_visible & sample["input_mask"]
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
        self.geometryLoss = GeometryLosses(weights)
        self.atlas_valid = torch.from_numpy(np.load(ASSETS / "uv_valid_1024.npy")).to(device)
        self.renderer = DiffuseRenderer(device, self.atlas_valid)
        self.photoLoss = PhotoLoss(device, weights)

    def __call__(self, prediction, sample):
        xyz, vertices, diffuse = prediction
        vertices = vertices.squeeze(0)
        geometry_loss = self.geometryLoss(
            xyz.squeeze(0), sample["target_xyz"], self.atlas_valid,
            vertices, sample["target_vertices"],
        )

        rendered, mesh_visible = self.renderer(
            vertices, diffuse.squeeze(0), sample["flame_to_world_mm"],
            sample["crop_intrinsics"], sample["world_to_camera_mm"],
        )
        photo_loss = self.photoLoss(rendered, mesh_visible, sample)
        return geometry_loss, photo_loss
