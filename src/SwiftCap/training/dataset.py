from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class SwiftCapDataset(Dataset):
    INPUTS = (
        "diffuse_images",
        "world_points",
        "camera_rays",
        "face_mask",
        "canonical_coordinates",
    )
    TARGETS = (
        "target_xyz",
        "target_xyz_valid",
        "target_diffuse",
        "target_diffuse_valid",
    )

    def __init__(self, root):
        self.root = Path(root)
        self.samples = sorted(path.parent for path in self.root.rglob("target_xyz.npy"))
        if not self.samples:
            raise ValueError(f"No prepared SwiftCap samples with target_xyz.npy in {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        priors = {
            name: torch.from_numpy(np.load(sample / f"{name}.npy", allow_pickle=False))
            for name in self.INPUTS
        }
        targets = {
            name: torch.from_numpy(np.load(sample / f"{name}.npy", allow_pickle=False))
            for name in self.TARGETS
        }
        return priors, targets
