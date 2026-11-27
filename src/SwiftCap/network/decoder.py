import torch
from torch import nn
from torch.nn import functional as F

from .encoders import ConvNorm, DecoderBlock, EncoderBlock, ResidualBlock


class ViewFusion(nn.Module):
    """Blend valid UV observations across views and build a common feature pyramid."""

    def __init__(self, value_dimension=32):
        super().__init__()
        self.full_channels = value_dimension + 8  # XYZ, RGB, coverage and UV mask.
        self.view_scorer = nn.Conv2d(value_dimension, 1, kernel_size=1, bias=False)
        nn.init.zeros_(self.view_scorer.weight)
        self.encode_half = EncoderBlock(self.full_channels, 16, stride=2)
        self.encode_quarter = EncoderBlock(16, 32, stride=2)
        self.encode_eighth = EncoderBlock(32, 64, stride=2)

    def view_weights(self, matched_features, valid):
        scores = self.view_scorer(matched_features).float()
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        return scores.softmax(dim=0) * valid

    def forward(
        self, matched_features, matched_valid, sampled_xyz, sampled_diffuse, uv_valid
    ):
        atlas_mask = uv_valid[None, None]
        valid = matched_valid & atlas_mask
        weights = self.view_weights(matched_features, valid)
        view_count = valid.sum(dim=0, keepdim=True)
        coverage = view_count / len(matched_features)
        features, xyz, diffuse = (
            (values * weights).sum(dim=0, keepdim=True)
            for values in (matched_features, sampled_xyz, sampled_diffuse)
        )
        full = torch.cat((features, xyz, diffuse, coverage, atlas_mask), dim=1)
        half = self.encode_half(full)
        quarter = self.encode_quarter(half)
        eighth = self.encode_eighth(quarter)
        return full, half, quarter, eighth


class UVMapDecoder(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.decode_quarter = DecoderBlock(64, 32)
        self.decode_half = DecoderBlock(32, 16)
        self.decode_full = nn.Sequential(
            ConvNorm(16 + input_channels, 16, kernel_size=1),
            nn.SiLU(),
            ResidualBlock(16, 16),
            nn.Conv2d(16, 3, kernel_size=1),
        )

    def forward(self, full, half, quarter, eighth):
        features = self.decode_quarter(eighth, quarter)
        features = self.decode_half(features, half)
        features = F.interpolate(
            features, size=full.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.decode_full(torch.cat((features, full), dim=1)).float()


class UVDecoder(nn.Module):
    """Decode geometry and diffuse from the same fused feature pyramid."""

    def __init__(self, value_dimension=32):
        super().__init__()
        self.fusion = ViewFusion(value_dimension)
        self.geometry_decoder = UVMapDecoder(self.fusion.full_channels)
        self.diffuse_decoder = UVMapDecoder(self.fusion.full_channels)

    def forward(
        self, matched_features, matched_valid, sampled_xyz, sampled_diffuse, uv_valid
    ):
        fused = self.fusion(
            matched_features, matched_valid, sampled_xyz, sampled_diffuse, uv_valid
        )
        geometry = self.geometry_decoder(*fused)
        diffuse = self.diffuse_decoder(*fused).sigmoid()
        return geometry * uv_valid, diffuse * uv_valid
