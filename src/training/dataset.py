import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset


class Dataset(TorchDataset):
    def __init__(self, root):
        self.samples = sorted(Path(root).glob("*/*/"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        frame = self.samples[index]
        arrays = (
            "input_rgb",
            "input_xyz",
            "input_cameraRay",
            "input_parse",
            "input_mask",
            "input_uv",
            "target_xyz",
            "target_vertices",
            "flame_to_world_mm",
        )
        sample = {
            name: torch.from_numpy(np.load(frame / f"{name}.npy")) for name in arrays
        }

        cameras = json.loads((frame / "cameras.json").read_text())
        for name in ("crop_intrinsics", "world_to_camera_mm"):
            sample[name] = torch.tensor([camera[name] for camera in cameras], dtype=torch.float32)
        return sample
