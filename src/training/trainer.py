from datetime import datetime

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms.functional import convert_image_dtype

from ..network.model import SwiftCapModel
from .dataset import Dataset
from .losses import TrainingLosses


class Trainer:
    def __init__(self, config, local_rank):
        self.config = config
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.device = torch.device("cuda", local_rank)

        self.model = DistributedDataParallel(
            SwiftCapModel().to(self.device),
            device_ids=[local_rank],
            broadcast_buffers=False,
        )
        self.losses = TrainingLosses(config.loss_weights, self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate
        )

    def train(self, resume):
        train_data = Dataset(self.config.data_dir)
        train_sampler = DistributedSampler(train_data, shuffle=True)
        train_loader = DataLoader(train_data, sampler=train_sampler, batch_size=None)

        checkpoint = self.config.checkpoint
        start_epoch = 1
        if resume is not None:
            checkpoint = resume
            start_epoch = self.resume(checkpoint)

        if self.rank == 0:
            run = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.writer = SummaryWriter(self.config.log / run, flush_secs=10)

        for epoch in range(start_epoch, self.config.epochs + 1):
            train_sampler.set_epoch(epoch)
            self.train_epoch(train_loader, epoch)
            if self.rank == 0:
                self.writer.flush()
                self.save(checkpoint, epoch)
        if self.rank == 0:
            self.writer.close()

    def train_epoch(self, loader, epoch):
        self.model.train()
        for step, sample in enumerate(loader, 1):
            losses = self.train_step(sample)
            loss_sums = torch.stack([value.detach() for value in losses.values()])
            dist.reduce(loss_sums, dst=0)
            if self.rank == 0:
                global_step = (epoch - 1) * len(loader) + step
                mean_losses = (loss_sums / self.world_size).tolist()
                for name, value in zip(losses, mean_losses):
                    self.writer.add_scalar(f"train/{name}", value, global_step)

    def train_step(self, sample):
        self.optimizer.zero_grad(set_to_none=True)
        sample = {name: tensor.to(self.device) for name, tensor in sample.items()}
        sample["input_rgb"] = convert_image_dtype(sample["input_rgb"], torch.float32)
        sample["input_parse"] = sample["input_parse"].float() / 9
        sample["input_uv"] = sample["input_uv"].float()
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.config.amp
        ):
            prediction = self.model(
                input_rgb=sample["input_rgb"],
                input_xyz=sample["input_xyz"],
                input_cameraRay=sample["input_cameraRay"],
                input_parse=sample["input_parse"],
                input_mask=sample["input_mask"],
                input_uv=sample["input_uv"]
            )
        geometry_loss, photo_loss = self.losses(prediction, sample)
        total_loss = geometry_loss + photo_loss
        total_loss.backward()
        self.optimizer.step()
        return {"total": total_loss, "geometry": geometry_loss, "photo": photo_loss}

    def save(self, path, epoch):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        checkpoint = {
            "epoch": epoch,
            "loss_weights": self.config.loss_weights,
            "model": self.model.module.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    def resume(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model.module.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        return checkpoint["epoch"] + 1
