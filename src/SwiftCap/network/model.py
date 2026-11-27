from torch import nn

from ..coordinates import PhotoGrid
from .decoder import UVDecoder
from .encoders import PhotoKeyEncoder, UVQueryEncoder
from .matcher import Matcher


class SwiftCapModel(nn.Module):
    """Reconstruct geometry and diffuse RGB for one capture in the FLAME UV atlas."""

    def __init__(self, key_dimension=32, value_dimension=32):
        super().__init__()
        self.query_encoder = UVQueryEncoder(key_dimension)
        self.photo_encoder = PhotoKeyEncoder(key_dimension, value_dimension)
        self.matcher = Matcher()
        self.uv_decoder = UVDecoder(value_dimension)

    def forward(
        self, diffuse_images, world_points, camera_rays, face_mask, canonical_coordinates
    ):
        query, uv_valid = self.query_encoder()
        keys, values = self.photo_encoder(
            diffuse_images, world_points, camera_rays, face_mask
        )
        matched_features, matched_valid, photo_xy = self.matcher(
            query, keys, values, canonical_coordinates, uv_valid, face_mask
        )
        # Read both full-resolution photo priors at the refined UV correspondences.
        grid = PhotoGrid.from_xy(photo_xy.movedim(1, -1))
        sampled_xyz = PhotoGrid.sample(world_points, grid) * matched_valid
        sampled_diffuse = PhotoGrid.sample(diffuse_images, grid) * matched_valid
        return self.uv_decoder(
            matched_features, matched_valid, sampled_xyz, sampled_diffuse, uv_valid
        )
