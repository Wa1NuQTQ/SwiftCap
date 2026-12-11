import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset


class Dataset(TorchDataset):
    VIEW_COUNT = 16
    INPUT_NAMES = (
        "input_rgb", "input_xyz", "input_cameraRay",
        "input_parse", "input_mask", "input_uv",
    )
    CAMERA_NAMES = ("crop_intrinsics", "world_to_camera_mm")
    TARGET_NAMES = ("target_xyz", "target_vertices", "flame_to_world_mm")

    def __init__(self, root):
        self.samples = sorted(Path(root).glob("*/*/"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        frame = self.samples[index]
        sample = {}
        for name in self.INPUT_NAMES + self.TARGET_NAMES:
            sample[name] = torch.from_numpy(np.load(frame / f"{name}.npy"))

        cameras = json.loads((frame / "cameras.json").read_text())
        for name in self.CAMERA_NAMES:
            sample[name] = torch.tensor([camera[name] for camera in cameras], dtype=torch.float32)
        return sample
