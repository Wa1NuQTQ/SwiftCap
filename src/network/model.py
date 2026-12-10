from torch import nn

from .attention import Matcher
from .decoder import Decoder
from .encoder import PhotoKeyEncoder, UVQueryEncoder


class SwiftCapModel(nn.Module):
    def __init__(self, key_dimension=32, value_dimension=32):
        super().__init__()
        self.query_encoder = UVQueryEncoder(key_dimension)
        self.photo_encoder = PhotoKeyEncoder(key_dimension, value_dimension)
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
        uv_query, atlas_valid = self.query_encoder()
        photo_keys, photo_values = self.photo_encoder(
            input_rgb, input_xyz, input_cameraRay, input_parse, input_mask
        )

        matched_features, matched_valid = self.matcher(
            uv_query, photo_keys, photo_values, input_uv, input_mask, self.query_encoder.query_valid
        )

        return self.decoder(
            matched_features, matched_valid, self.query_encoder.query_valid, atlas_valid
        )
