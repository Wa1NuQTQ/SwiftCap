import math
import random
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
        self.steps_per_epoch = len(train_sampler)

        self.checkpoint = resume or self.config.checkpoint
        start_epoch = 1
        completed_steps = 0
        if resume is not None:
            start_epoch, completed_steps = self.resume(resume)

        if self.rank == 0:
            run = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.writer = SummaryWriter(self.config.log / run, flush_secs=10)

        for epoch in range(start_epoch, self.config.epochs + 1):
            train_sampler.set_epoch(epoch)
            indices = list(train_sampler)[completed_steps:]
            train_loader = DataLoader(train_data, sampler=indices, batch_size=None)
            self.train_epoch(train_loader, epoch, completed_steps)
            completed_steps = 0

        if self.rank == 0:
            self.writer.close()

    def train_epoch(self, loader, epoch, completed_steps):
        self.model.train()
        views_by_step = self.sample_views(epoch)
        for step, frame in enumerate(loader, start=completed_steps + 1):
            global_step = (epoch - 1) * self.steps_per_epoch + step
            lr = self.learning_rate(global_step)
            self.optimizer.param_groups[0]["lr"] = lr

            views = views_by_step[step - 1]
            sample = self.prepare_sample(frame, views)
            losses = self.train_step(sample)
            self.log_step(global_step, lr, len(views), losses)

            save_step = global_step % self.config.save_interval == 0
            if self.rank == 0 and (save_step or step == self.steps_per_epoch):
                self.writer.flush()
                self.save(epoch, global_step)

    def sample_views(self, epoch):
        count_rng = random.Random(epoch)
        view_rng = random.Random(f"{epoch}:{self.rank}")
        cameras = range(Dataset.VIEW_COUNT)
        views = []
        for _ in range(self.steps_per_epoch):
            count = count_rng.randint(self.config.min_views, Dataset.VIEW_COUNT)
            views.append(sorted(view_rng.sample(cameras, count)))
        return views

    def prepare_sample(self, frame, views):
        sample = {}
        for name in Dataset.INPUT_NAMES + Dataset.CAMERA_NAMES:
            sample[name] = frame[name][views].to(self.device)
        for name in Dataset.TARGET_NAMES:
            sample[name] = frame[name].to(self.device)

        sample["input_rgb"] = convert_image_dtype(sample["input_rgb"], torch.float32)
        sample["input_parse"] = sample["input_parse"].float() / 9
        sample["input_uv"] = sample["input_uv"].float()
        return sample

    def train_step(self, sample):
        self.optimizer.zero_grad(set_to_none=True)
        inputs = {name: sample[name] for name in Dataset.INPUT_NAMES}
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.config.amp):
            prediction = self.model(**inputs)

        geometry_loss, photo_loss = self.losses(prediction, sample)
        total_loss = geometry_loss + photo_loss
        total_loss.backward()
        self.optimizer.step()
        return {"total": total_loss, "geometry": geometry_loss, "photo": photo_loss}

    def log_step(self, step, lr, view_count, losses):
        loss_sums = torch.stack([value.detach() for value in losses.values()])
        dist.reduce(loss_sums, dst=0)
        if self.rank == 0:
            self.writer.add_scalar("train/lr", lr, step)
            self.writer.add_scalar("train/views", view_count, step)
            mean_losses = (loss_sums / self.world_size).tolist()
            for name, value in zip(losses, mean_losses):
                self.writer.add_scalar(f"train/{name}", value, step)

    def learning_rate(self, global_step):
        warmup_steps = self.config.warmup_epochs * self.steps_per_epoch
        total_steps = self.config.epochs * self.steps_per_epoch
        if global_step <= warmup_steps:
            factor = global_step / warmup_steps
        else:
            progress = (global_step - warmup_steps) / (total_steps - warmup_steps)
            factor = 0.5 * (1 + math.cos(math.pi * progress))

        minimum = self.config.min_learning_rate
        return minimum + (self.config.learning_rate - minimum) * factor

    def save(self, epoch, step):
        path = self.checkpoint
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        checkpoint = {
            "epoch": epoch,
            "step": step,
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
        completed_epochs, completed_steps = divmod(checkpoint["step"], self.steps_per_epoch)
        return completed_epochs + 1, completed_steps
