import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

from .trainer import Trainer


# 训练配置
@dataclass
class TrainConfig:
    data_dir: Path = Path("data/train")
    checkpoint: Path = Path("checkpoints/masked-average/latest.pt")
    save_interval: int = 500
    log: Path = Path("logs")

    amp: bool = True
    min_views: int = 4

    epochs: int = 20
    warmup_epochs: int = 1
    learning_rate: float = 1e-5
    min_learning_rate: float = 1e-6

    loss_weights: dict[str, float] = field(
        default_factory=lambda: {
            # 几何
            "xyz": 300.0,
            "vertex": 60.0,
            "laplacian": 0.1,
            # 渲染
            "photo_l1": 1.0,
            "lpips": 0.3,
            "photo_vertex_gradient": 0.01,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")

    config = TrainConfig()
    trainer = Trainer(config, local_rank)
    trainer.train(resume=args.resume)

    dist.destroy_process_group()
