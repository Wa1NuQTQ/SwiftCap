import torch
from torch import nn
from torch.nn import functional as F

from ..coordinates import UVAtlas


class ConvNorm(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.GroupNorm(8, out_channels),
        )


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            *ConvNorm(in_channels, out_channels),
            nn.SiLU(),
            *ConvNorm(out_channels, out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else ConvNorm(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, inputs):
        return F.silu(self.layers(inputs) + self.shortcut(inputs))


class EncoderBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__(
            *ConvNorm(in_channels, out_channels, stride=stride),
            nn.SiLU(),
            ResidualBlock(out_channels, out_channels),
            ResidualBlock(out_channels, out_channels),
        )


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels):
        super().__init__()
        self.up_projection = nn.Sequential(
            *ConvNorm(in_channels, skip_channels),
            nn.SiLU(),
        )
        self.refine = nn.Sequential(
            ResidualBlock(2 * skip_channels, skip_channels),
            ResidualBlock(skip_channels, skip_channels),
        )

    def forward(self, features, skip):
        features = F.interpolate(
            features, scale_factor=2, mode="bilinear", align_corners=False
        )
        features = self.up_projection(features)
        return self.refine(torch.cat((features, skip), dim=1))


class UNet(nn.Module):
    INPUT_STRIDE = 4

    def __init__(self, in_channels, out_channels):
        super().__init__()
        stem_channels = 16
        stage_channels = (
            (stem_channels, 32),
            (32, 64),
            (64, 128),
            (128, 256),
        )

        self.stem = EncoderBlock(in_channels, stem_channels)
        self.down_blocks = nn.ModuleList(
            EncoderBlock(shallow, deep, stride=2)
            for shallow, deep in stage_channels
        )
        self.up_blocks = nn.ModuleList(
            DecoderBlock(deep, shallow)
            for shallow, deep in reversed(stage_channels)
        )
        self.feature_channels = in_channels + stem_channels
        self.head = nn.Conv2d(
            self.feature_channels, out_channels, kernel_size=1, bias=False
        )

    def forward_features(self, inputs):
        # Keep the feature grid centered on 4×4 blocks of the original image.
        inputs = F.avg_pool2d(inputs, self.INPUT_STRIDE)
        features = self.stem(inputs)
        skips = []
        for down in self.down_blocks:
            skips.append(features)
            features = down(features)

        for up, skip in zip(self.up_blocks, reversed(skips)):
            features = up(features, skip)

        return torch.cat((features, inputs), dim=1)

    def forward(self, inputs):
        return self.head(self.forward_features(inputs))


class PhotoKeyEncoder(nn.Module):
    """Encode each 512×512 photo as 128×128 keys and values."""

    def __init__(self, key_dimension=32, value_dimension=32):
        super().__init__()
        self.encoder = UNet(in_channels=10, out_channels=key_dimension)
        self.value_projection = nn.Conv2d(
            self.encoder.feature_channels, value_dimension, kernel_size=1, bias=False
        )

    def forward(self, diffuse_images, world_points, camera_rays, face_mask):
        mask = face_mask.float()
        inputs = torch.cat(
            (
                diffuse_images.float(),
                world_points.float(),
                camera_rays.float(),
                mask,
            ),
            dim=1,
        )
        inputs[:, :-1].mul_(mask)
        features = self.encoder.forward_features(inputs)
        keys = self.encoder.head(features).float()
        values = self.value_projection(features).float()
        coarse_mask = F.max_pool2d(mask, self.encoder.INPUT_STRIDE)
        return keys.mul_(coarse_mask), values.mul_(coarse_mask)


class UVQueryEncoder(nn.Module):
    """Return 128×128 queries and the original 512×512 UV mask."""

    VALID_MASK = UVAtlas.VALID_MASK

    def __init__(self, key_dimension=32):
        super().__init__()
        valid = UVAtlas.load_valid(self.VALID_MASK)
        height, width = valid.shape
        v, u = torch.meshgrid(
            2 * (torch.arange(height).float() + 0.5) / height - 1,
            2 * (torch.arange(width).float() + 0.5) / width - 1,
            indexing="ij",
        )
        uv_inputs = torch.stack((u, v, valid.float())).unsqueeze(0)
        self.register_buffer("uv_inputs", uv_inputs, persistent=False)
        self.register_buffer("uv_valid", valid, persistent=False)
        self.encoder = UNet(in_channels=3, out_channels=key_dimension)

    def forward(self):
        return self.encoder(self.uv_inputs).float(), self.uv_valid
