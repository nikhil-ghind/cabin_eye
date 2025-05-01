import argparse
import os
import yaml
import torch
from torch.utils.data import DataLoader
import mlflow

from src.models.retinanet import build_retinanet
from src.training.dataset import SVIRODataset, collate_fn
from src.training.trainer import DetectionTrainer


def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = cfg["num_classes"]

    train_ds = SVIRODataset(cfg["data_dir"], "train")
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              collate_fn=collate_fn, num_workers=4)

    model = build_retinanet(num_classes, pretrained=cfg.get("pretrained", True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    mlflow.set_experiment(cfg.get("experiment_name", "cabin_eye"))

    with mlflow.start_run(run_name="retinanet"):
        mlflow.log_params(cfg)
        trainer = DetectionTrainer(model, optimizer, scheduler, device)

        for epoch in range(1, cfg["epochs"] + 1):
            loss = trainer.train_one_epoch(train_loader, epoch)
            scheduler.step()
            print(f"[RetinaNet] Epoch {epoch}/{cfg['epochs']} loss={loss:.4f}")

        trainer.save_checkpoint(os.path.join(cfg["checkpoint_dir"], "retinanet_last.pt"))
        mlflow.pytorch.log_model(model, "retinanet_model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/retinanet.yaml")
    main(parser.parse_args())
