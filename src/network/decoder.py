import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import ASSETS
from .encoder import ResidualBlock


class ViewFusion(nn.Module):
    def __init__(self, value_dimension=32):
        super().__init__()
        self.view_scorer = nn.Conv2d(value_dimension, 1, kernel_size=1, bias=False)
        nn.init.zeros_(self.view_scorer.weight)

    @staticmethod
    def view_weights(scores, valid):
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        return scores.softmax(dim=0) * valid

    def forward(self, matched_features, matched_valid):
        scores = self.view_scorer(matched_features).float()
        weights = self.view_weights(scores, matched_valid)
        return (matched_features * weights).sum(dim=0, keepdim=True)


class UVMapDecoder(nn.Module):
    def __init__(self, in_channels, upsample):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            ResidualBlock(32),
            ResidualBlock(32),
            ResidualBlock(32),
        )
        self.upsample = upsample
        self.output = nn.Sequential(
            nn.Conv2d(32 + 1, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 3, kernel_size=1),
        )

    def forward(self, inputs, atlas_valid):
        features = self.refine(inputs)
        features = self.upsample(features)
        features = torch.cat((features, atlas_valid[None, None]), dim=1)
        return self.output(features).float()


class Decoder(nn.Module):
    def __init__(self, value_dimension=32):
        super().__init__()
        self.fusion = ViewFusion(value_dimension)
        self.geometry_decoder = UVMapDecoder(
            value_dimension + 1,
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        )
        self.diffuse_decoder = UVMapDecoder(
            value_dimension + 1,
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

    def sample_vertices(self, xyz):
        vertices = F.grid_sample(xyz, self.vertex_grid, align_corners=False)
        vertices = vertices / self.vertex_weights
        return vertices.squeeze(-1).transpose(1, 2)

    def forward(self, matched_features, matched_valid, uv_valid_512, atlas_valid):
        fused = self.fusion(matched_features, matched_valid)
        inputs = torch.cat((fused, uv_valid_512[None, None]), dim=1)

        xyz = self.geometry_decoder(inputs, atlas_valid) * atlas_valid
        vertices = self.sample_vertices(xyz)
        diffuse = self.diffuse_decoder(inputs, atlas_valid).sigmoid()
        return xyz, vertices, diffuse * atlas_valid
