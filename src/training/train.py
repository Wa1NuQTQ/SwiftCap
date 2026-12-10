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
    checkpoint: Path = Path("checkpoints/resenc-16views/latest.pt")
    log: Path = Path("logs")

    amp: bool = True

    epochs: int = 20
    learning_rate: float = 1e-4

    loss_weights: dict[str, float] = field(
        default_factory=lambda: {
            # 几何
            "xyz": 5.0,
            "vertex": 1.0,
            # 渲染
            "photo_l1": 1.0,
            "lpips": 0.3,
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
