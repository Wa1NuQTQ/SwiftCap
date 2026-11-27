import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..network import SwiftCapModel
from .dataset import SwiftCapDataset


class Trainer:
    def __init__(self, device, lr, xyz_weight, amp):
        self.device = torch.device(device)
        self.xyz_weight = xyz_weight
        self.amp = amp
        self.model = SwiftCapModel().to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)

    def loader(self, root, workers, shuffle):
        return DataLoader(
            SwiftCapDataset(root),
            batch_size=None,
            shuffle=shuffle,
            num_workers=workers,
            pin_memory=self.device.type == "cuda",
        )

    @staticmethod
    def masked_l1(prediction, target, valid):
        error = torch.where(valid, prediction - target, 0)
        scalar_count = valid.sum().clamp_min(1) * prediction.shape[0]
        return error.abs().sum() / scalar_count

    def run_epoch(self, loader, training):
        self.model.train(training)
        uv_valid = self.model.query_encoder.uv_valid.cpu()
        totals = torch.zeros(2, device=self.device)
        xyz_count = diffuse_count = 0

        with torch.set_grad_enabled(training):
            for priors, targets in loader:
                # Skip empty supervision on the host before copying view tensors.
                xyz_valid = targets["target_xyz_valid"].cpu() & uv_valid
                diffuse_valid = targets["target_diffuse_valid"].cpu() & uv_valid
                has_xyz = xyz_valid.any().item()
                has_diffuse = diffuse_valid.any().item()
                if not (has_xyz or has_diffuse):
                    continue

                priors = {
                    name: tensor.to(self.device, non_blocking=True)
                    for name, tensor in priors.items()
                }
                target_xyz = targets["target_xyz"].to(self.device, non_blocking=True)
                target_diffuse = targets["target_diffuse"].to(self.device, non_blocking=True)
                xyz_valid = xyz_valid.to(self.device, non_blocking=True)
                diffuse_valid = diffuse_valid.to(self.device, non_blocking=True)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    self.device.type, dtype=torch.bfloat16, enabled=self.amp
                ):
                    xyz, diffuse = self.model(**priors)

                xyz_loss = self.masked_l1(xyz[0], target_xyz, xyz_valid)
                diffuse_loss = self.masked_l1(diffuse[0], target_diffuse, diffuse_valid)
                if training:
                    (self.xyz_weight * xyz_loss + diffuse_loss).backward()
                    self.optimizer.step()

                totals += torch.stack((xyz_loss, diffuse_loss)).detach()
                xyz_count += has_xyz
                diffuse_count += has_diffuse

        if not (xyz_count or diffuse_count):
            raise ValueError(f"No valid UV supervision in {loader.dataset.root}")
        return tuple(
            total / count if count else None
            for total, count in zip(totals.tolist(), (xyz_count, diffuse_count))
        )

    @staticmethod
    def report(split, losses):
        xyz, diffuse = ("n/a" if loss is None else f"{loss:.6f}" for loss in losses)
        return f"{split} XYZ (m) {xyz}  diffuse {diffuse}"

    def save(self, path, epoch):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "epoch": epoch,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            temporary,
        )
        temporary.replace(path)

    def resume(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        return checkpoint["epoch"] + 1

    @classmethod
    def main(cls):
        parser = argparse.ArgumentParser(description="Train the standalone SwiftCap network.")
        parser.add_argument("--train-data", type=Path, required=True)
        parser.add_argument("--val-data", type=Path)
        parser.add_argument("--output", type=Path, required=True, help="Latest checkpoint path.")
        parser.add_argument("--resume", type=Path)
        parser.add_argument("--device", default="cuda")
        parser.add_argument("--epochs", type=int, default=20, help="Total number of epochs.")
        parser.add_argument("--lr", type=float, default=1e-4)
        parser.add_argument("--xyz-weight", type=float, default=1.0)
        parser.add_argument("--workers", type=int, default=0)
        parser.add_argument("--amp", action="store_true", help="Use bfloat16 autocast.")
        args = parser.parse_args()

        trainer = cls(args.device, args.lr, args.xyz_weight, args.amp)
        train_loader = trainer.loader(args.train_data, args.workers, shuffle=True)
        val_loader = (
            trainer.loader(args.val_data, args.workers, shuffle=False) if args.val_data else None
        )
        start_epoch = trainer.resume(args.resume) if args.resume else 1

        for epoch in range(start_epoch, args.epochs + 1):
            train_losses = trainer.run_epoch(train_loader, training=True)
            message = f"Epoch {epoch}  {trainer.report('train', train_losses)}"
            if val_loader is not None:
                val_losses = trainer.run_epoch(val_loader, training=False)
                message += f"  {trainer.report('val', val_losses)}"
            trainer.save(args.output, epoch)
            print(message, flush=True)


if __name__ == "__main__":
    Trainer.main()
