import numpy as np
import nvdiffrast.torch as dr
import torch
from torch.nn import functional as F

from .. import ASSETS


class DiffuseRenderer:
    PHOTO_SIZE = 512
    SUBPIXEL = 1 / 16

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

    def rasterize(self, vertices, flame_to_world_mm, intrinsics, extrinsics):
        vertices_world = F.linear(vertices, flame_to_world_mm[:, :3], flame_to_world_mm[:, 3])
        clip = self.project(vertices_world, intrinsics, extrinsics)
        resolution = (self.PHOTO_SIZE, self.PHOTO_SIZE)
        raster, _ = dr.rasterize(self.context, clip, self.faces, resolution)
        return clip, raster

    @torch.no_grad()
    def visibility(self, vertices, flame_to_world_mm, intrinsics, extrinsics):
        _, raster = self.rasterize(vertices, flame_to_world_mm, intrinsics, extrinsics)
        return (raster[..., 3] > 0)[:, None]

    @torch.no_grad()
    def unstable_pixels(self, clip, raster):
        xy = clip[..., :2] / clip[..., 3:] * (self.PHOTO_SIZE / 2)
        triangles = xy[:, self.faces]
        edges = triangles - triangles.roll(1, dims=2)
        a, b, _ = edges.unbind(dim=2)
        twice_area = (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).abs()
        longest = edges.norm(dim=-1).amax(dim=2)
        unstable = twice_area < self.SUBPIXEL * longest
        unstable = F.pad(unstable, (1, 0))  # 三角形编号从 1 开始，0 为背景。
        views = torch.arange(clip.size(0), device=clip.device)[:, None, None]
        return unstable[views, raster[..., 3].long()]

    def __call__(self, vertices, diffuse, flame_to_world_mm, intrinsics, extrinsics):
        clip, raster = self.rasterize(vertices, flame_to_world_mm, intrinsics, extrinsics)
        uv, _ = dr.interpolate(self.uv[None], raster, self.faces)
        if uv.requires_grad:
            unstable = self.unstable_pixels(clip, raster)
            uv = torch.where(unstable[..., None], uv.detach(), uv)

        texture = torch.cat((diffuse, self.uv_valid)).permute(1, 2, 0).contiguous()
        rgba = dr.texture(texture[None], uv, filter_mode="linear", boundary_mode="clamp")
        rgb, weight = rgba.split((3, 1), dim=-1)
        rgb = rgb / weight.clamp_min(1e-6)
        rgb = rgb.masked_fill((raster[..., 3:] == 0) | (weight == 0), 0)
        rgb = dr.antialias(rgb.contiguous(), raster, clip, self.faces)
        return rgb.movedim(-1, 1)
