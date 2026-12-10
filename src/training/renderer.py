import numpy as np
import nvdiffrast.torch as dr
import torch
from torch.nn import functional as F

from .. import ASSETS


class DiffuseRenderer:
    PHOTO_SIZE = 512

    def __init__(self, device, atlas_valid):
        self.context = dr.RasterizeCudaContext(device=device)
        self.uv_valid = atlas_valid[None].float()
        self.faces = torch.from_numpy(np.load(ASSETS / "template_faces.npy")).to(device)
        self.uv = torch.from_numpy(np.load(ASSETS / "template_vertex_uv.npy")).to(device)

    def project(self, vertices, intrinsics, extrinsics):
        camera = vertices @ extrinsics[:, :, :3].transpose(1, 2) + extrinsics[:, None, :, 3]
        depth = camera[..., 2:3]
        pixel_xy_times_depth = (camera @ intrinsics.transpose(1, 2))[..., :2]
        clip_xy = 2 * (pixel_xy_times_depth + 0.5 * depth) / self.PHOTO_SIZE - depth
        far = depth.amax(dim=1, keepdim=True) * 1.01
        near = depth.amin(dim=1, keepdim=True).clamp_min(0.01) * 0.5
        clip_z = ((far + near) * depth - 2 * far * near) / (far - near)
        return torch.cat((clip_xy, clip_z, depth), dim=-1).contiguous()

    def __call__(self, vertices, diffuse, flame_to_world_mm, intrinsics, extrinsics):
        vertices_world = F.linear(vertices, flame_to_world_mm[:, :3], flame_to_world_mm[:, 3])
        clip = self.project(vertices_world, intrinsics, extrinsics)
        resolution = (self.PHOTO_SIZE, self.PHOTO_SIZE)
        raster, _ = dr.rasterize(self.context, clip, self.faces, resolution)
        uv, _ = dr.interpolate(self.uv[None], raster, self.faces)

        texture = torch.cat((diffuse, self.uv_valid)).permute(1, 2, 0).contiguous()
        rgba = dr.texture(texture[None], uv, filter_mode="linear", boundary_mode="clamp")
        rgb, weight = rgba.movedim(-1, 1).split((3, 1), dim=1)
        visible = (raster[..., 3] > 0)[:, None] & (weight > 0)
        rgb = rgb / weight.clamp_min(1e-6)
        return rgb, visible
