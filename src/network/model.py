import torch
from torch import nn
from torch.nn import functional as F

from .attention import Matcher
from .decoder import Decoder
from .encoder import PhotoEncoder, UVQueryEncoder


class SwiftCapModel(nn.Module):
    def __init__(self, key_dimension=32, value_dimension=32):
        super().__init__()
        self.query_encoder = UVQueryEncoder(key_dimension)
        self.photo_encoder = PhotoEncoder(key_dimension, value_dimension)
        self.matcher = Matcher()
        self.decoder = Decoder(value_dimension)

    def forward(
        self,
        input_rgb,
        input_xyz,
        input_cameraRay,
        input_parse,
        input_mask,
        input_uv,
    ):
        query, atlas_valid = self.query_encoder()
        keys, values = self.photo_encoder(
            input_rgb, input_xyz, input_cameraRay, input_parse, input_mask
        )

        query_valid = self.query_encoder.query_valid
        with torch.autocast(query.device.type, enabled=False):
            matched_values, photo_xy, matched_valid = self.matcher(
                query, keys, values, input_uv, input_mask, query_valid
            )
            observations = self.sample_observations(
                input_xyz, input_rgb, input_mask, photo_xy, matched_valid
            )

        return self.decoder(
            matched_values, observations, query_valid, self.query_encoder.template_xyz, atlas_valid
        )

    def sample_observations(self, input_xyz, input_rgb, input_mask, photo_xy, matched_valid):
        grid = self.matcher.photo_grid(photo_xy.movedim(1, -1))
        photo = torch.cat((input_xyz.float(), input_rgb, input_mask), dim=1)
        observations = F.grid_sample(photo, grid, align_corners=False)
        return observations * matched_valid
