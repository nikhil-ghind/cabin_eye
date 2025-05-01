import time
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import mlflow


class DetectionTrainer:
    def __init__(self, model, optimizer, scheduler=None,
                 device: str = "cuda", scaler: GradScaler = None):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.scaler = scaler or GradScaler()

    def train_one_epoch(self, loader: DataLoader, epoch: int):
        self.model.train()
        total_loss = 0.0
        for images, targets in loader:
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            with autocast():
                loss_dict = self.model(images, targets)
                loss = sum(loss_dict.values())

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += loss.item()

        mean_loss = total_loss / len(loader)
        mlflow.log_metric("train_loss", mean_loss, step=epoch)
        return mean_loss

    def save_checkpoint(self, path: str):
        torch.save({"model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict()}, path)
