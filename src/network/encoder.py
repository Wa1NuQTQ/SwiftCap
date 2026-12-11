import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .. import ASSETS


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.SiLU()

    def forward(self, inputs):
        residual = self.layers(inputs)
        return self.activation(inputs + residual)


class EncoderBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        super().__init__(
            nn.Conv2d(
                in_channels, out_channels, kernel_size, stride=stride,
                padding=(kernel_size - 1) // 2, bias=False,
            ),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            ResidualBlock(out_channels),
            ResidualBlock(out_channels),
        )


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, skip_channels, kernel_size=2, stride=2,
        )
        conv_norm = nn.Sequential(
            nn.Conv2d(2 * skip_channels, skip_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, skip_channels),
        )
        self.refine = nn.Sequential(conv_norm, nn.SiLU())

    def forward(self, features, skip):
        features = self.upsample(features)
        return self.refine(torch.cat((features, skip), dim=1))


class UNet(nn.Module):
    def __init__(self, in_channels, channels=(16, 32, 64, 128, 256), full_resolution=False):
        super().__init__()
        full, half, quarter, eighth, bottleneck = channels
        self.stem = EncoderBlock(in_channels, full)
        self.down_blocks = nn.ModuleList([
            EncoderBlock(full, half, kernel_size=2, stride=2),
            EncoderBlock(half, quarter, kernel_size=2, stride=2),
            EncoderBlock(quarter, eighth, kernel_size=2, stride=2),
            EncoderBlock(eighth, bottleneck, kernel_size=2, stride=2),
        ])
        self.up_blocks = nn.ModuleList([
            DecoderBlock(bottleneck, eighth),
            DecoderBlock(eighth, quarter),
            DecoderBlock(quarter, half),
        ])
        self.restore_full = DecoderBlock(half, full) if full_resolution else None
        self.feature_channels = full if full_resolution else half

    def forward(self, inputs):
        full = self.stem(inputs)
        half = self.down_blocks[0](full)
        quarter = self.down_blocks[1](half)
        eighth = self.down_blocks[2](quarter)
        bottleneck = self.down_blocks[3](eighth)

        features = self.up_blocks[0](bottleneck, eighth)
        features = self.up_blocks[1](features, quarter)
        features = self.up_blocks[2](features, half)
        if self.restore_full is not None:
            features = self.restore_full(features, full)
        return features


class PhotoEncoder(nn.Module):
    def __init__(self, key_dimension=32, value_dimension=32):
        super().__init__()
        self.encoder = UNet(
            in_channels=10, channels=(16, 48, 96, 192, 384), full_resolution=True
        )
        self.key_projection = nn.Conv2d(
            self.encoder.feature_channels, key_dimension, kernel_size=1
        )
        self.value_projection = nn.Conv2d(
            self.encoder.feature_channels, value_dimension, kernel_size=1
        )

        nn.init.zeros_(self.key_projection.weight)
        nn.init.zeros_(self.key_projection.bias)

    def forward(self, input_rgb, input_xyz, input_cameraRay, input_parse, input_mask):
        inputs = torch.cat((input_rgb, input_xyz, input_cameraRay, input_parse), dim=1)
        if self.training:
            features = checkpoint(self.encoder, inputs, use_reentrant=False)
        else:
            features = self.encoder(inputs)
        with torch.autocast(features.device.type, enabled=False):
            features = features.float()
            keys = self.key_projection(features)
            values = self.value_projection(features)
        return keys * input_mask, values * input_mask


class UVQueryEncoder(nn.Module):
    def __init__(self, key_dimension=32):
        super().__init__()
        uv = torch.from_numpy(np.load(ASSETS / "template_uv.npy"))
        xyz = torch.from_numpy(np.load(ASSETS / "template_xyz.npy"))
        template_parse = torch.from_numpy(np.load(ASSETS / "template_parse.npy"))
        query_valid = torch.from_numpy(np.load(ASSETS / "uv_valid_512.npy"))

        self.register_buffer("uv", uv[None], persistent=False)
        self.register_buffer("template_xyz", xyz[None], persistent=False)
        self.register_buffer("parts", template_parse[None, None].float() / 9, persistent=False)

        self.register_buffer("uv_valid", template_parse != 0, persistent=False)
        self.register_buffer("query_valid", query_valid, persistent=False)

        self.encoder = UNet(in_channels=6)
        self.query_projection = nn.Conv2d(
            self.encoder.feature_channels, key_dimension, kernel_size=1
        )

    def forward(self):
        inputs = torch.cat((self.uv, self.template_xyz, self.parts), dim=1)
        features = self.encoder(inputs)
        query = self.query_projection(features).float()
        return query, self.uv_valid
