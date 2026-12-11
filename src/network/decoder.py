import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import ASSETS
from .encoder import UNet


class ViewFusion(nn.Module):
    def forward(self, matched_values, observations, template_xyz):
        visible = observations[:, -1:] > 0
        view_count = visible.sum(dim=0, keepdim=True)
        observed = view_count > 0
        view_count = view_count.clamp_min(1)
        fused = (matched_values * visible).sum(dim=0, keepdim=True) / view_count

        mean_observations = observations.sum(dim=0, keepdim=True) / view_count
        initial_xyz, initial_rgb = self.initial_maps(mean_observations, template_xyz)
        return fused, initial_xyz, initial_rgb, observed

    @staticmethod
    def initial_maps(observations, template_xyz):
        maps = F.interpolate(observations, scale_factor=2, mode="bilinear", align_corners=False)
        xyz, rgb, support = maps.split((3, 3, 1), dim=1)
        weight = support.clamp_min(1e-6)
        initial_xyz = torch.where(support > 0, xyz / weight, template_xyz)
        initial_rgb = torch.where(support > 0, rgb / weight, 0.5)
        return initial_xyz, initial_rgb


class UVMapDecoder(nn.Module):
    def __init__(self, in_channels, upsample, residual_scale=1.0):
        super().__init__()
        self.refine = UNet(in_channels, channels=(32, 32, 48, 64, 96), full_resolution=True)
        self.upsample = upsample
        self.residual_scale = residual_scale
        self.output = nn.Sequential(
            nn.Conv2d(32 + 3 + 1, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 3, kernel_size=1),
        )

        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, inputs, initial, atlas_valid):
        features = self.refine(inputs)
        features = self.upsample(features)
        features = torch.cat((features, initial * atlas_valid, atlas_valid[None, None]), dim=1)
        residual = self.output(features).float()
        return (initial + self.residual_scale * residual) * atlas_valid


class Decoder(nn.Module):
    def __init__(self, value_dimension=32):
        super().__init__()
        self.fusion = ViewFusion()
        shared_channels = value_dimension + 2
        self.geometry_decoder = UVMapDecoder(
            shared_channels + 6,
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            residual_scale=0.01,
        )
        self.diffuse_decoder = UVMapDecoder(
            shared_channels + 3,
            nn.Sequential(
                nn.Conv2d(32, 4 * 32, kernel_size=1),
                nn.PixelShuffle(2),
            ),
        )

        uv = torch.from_numpy(np.load(ASSETS / "template_vertex_uv.npy"))
        grid = (2 * uv - 1)[None, :, None]
        valid = torch.from_numpy(np.load(ASSETS / "uv_valid_1024.npy")).float()
        weights = F.grid_sample(valid[None, None], grid, align_corners=False)
        self.register_buffer("vertex_grid", grid, persistent=False)
        self.register_buffer("vertex_weights", weights, persistent=False)

    def forward(self, matched_values, observations, query_valid, template_xyz, atlas_valid):
        fused, initial_xyz, initial_rgb, observed = self.fusion(
            matched_values, observations, template_xyz
        )
        shared = torch.cat((fused, query_valid[None, None], observed), dim=1)

        xyz = self.decode_geometry(shared, initial_xyz, template_xyz, atlas_valid)
        vertices = self.sample_vertices(xyz)
        diffuse = self.decode_diffuse(shared, initial_rgb, atlas_valid)
        return xyz, vertices, diffuse

    def decode_geometry(self, shared, initial_xyz, template_xyz, atlas_valid):
        displacement = (initial_xyz - template_xyz) * atlas_valid
        displacement = F.avg_pool2d(displacement, 2) / self.geometry_decoder.residual_scale
        position = F.avg_pool2d(template_xyz, 2) * 10
        inputs = torch.cat((shared, displacement, position), dim=1)
        return self.geometry_decoder(inputs, initial_xyz, atlas_valid)

    def sample_vertices(self, xyz):
        # UV 岛边缘只用有效纹素插值，避免背景零值拉偏顶点。
        vertices = F.grid_sample(xyz, self.vertex_grid, align_corners=False)
        vertices = vertices / self.vertex_weights
        return vertices.squeeze(-1).transpose(1, 2)

    def decode_diffuse(self, shared, initial_rgb, atlas_valid):
        color = F.avg_pool2d((initial_rgb - 0.5) * atlas_valid, 2)
        inputs = torch.cat((shared, color), dim=1)
        diffuse = self.diffuse_decoder(inputs, initial_rgb, atlas_valid)
        return diffuse.clamp(0, 1)
