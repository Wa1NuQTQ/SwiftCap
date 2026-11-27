from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


class PhotoGrid:
    """Sampling convention for XY indices divided by the 512-pixel photo size."""

    SIZE = 512

    @classmethod
    def from_xy(cls, photo_xy):
        # RDF XY is pixel indices divided by SIZE, including for low-res features.
        return 2 * photo_xy - 1 + 1 / cls.SIZE

    @staticmethod
    def sample(photo, grid):
        return F.grid_sample(photo, grid, align_corners=False)

    @classmethod
    def face_support(cls, face_mask, photo_xy, grid):
        last_pixel = (cls.SIZE - 1) / cls.SIZE
        inside = ((photo_xy >= 0) & (photo_xy <= last_pixel)).all(dim=-1)
        support = cls.sample(face_mask.float(), grid)[:, 0]
        return inside & (support >= 0.99)


class UVAtlas:
    """Full 512-pixel FLAME atlas and its per-texel surface mask."""

    ASSETS = Path(__file__).resolve().parent / "assets" / "registration"
    VALID_MASK = ASSETS / "uv_valid.npy"

    @staticmethod
    def load_valid(path):
        return torch.from_numpy(np.load(path, allow_pickle=False))
