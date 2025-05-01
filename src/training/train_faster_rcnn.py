import argparse
import os
import yaml
import torch
from torch.utils.data import DataLoader
import mlflow

from src.models.faster_rcnn import build_faster_rcnn
from src.training.dataset import SVIRODataset, collate_fn
from src.training.trainer import DetectionTrainer


def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_classes = cfg["num_classes"] + 1  # +1 for background

    train_ds = SVIRODataset(cfg["data_dir"], "train")
    val_ds   = SVIRODataset(cfg["data_dir"], "val")
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              collate_fn=collate_fn, num_workers=4)

    model = build_faster_rcnn(num_classes, pretrained=cfg.get("pretrained", True))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    mlflow.set_experiment(cfg.get("experiment_name", "cabin_eye"))

    with mlflow.start_run(run_name="faster_rcnn"):
        mlflow.log_params(cfg)
        trainer = DetectionTrainer(model, optimizer, scheduler, device)

        for epoch in range(1, cfg["epochs"] + 1):
            loss = trainer.train_one_epoch(train_loader, epoch)
            scheduler.step()
            print(f"[FasterRCNN] Epoch {epoch}/{cfg['epochs']} loss={loss:.4f}")

        trainer.save_checkpoint(os.path.join(cfg["checkpoint_dir"], "faster_rcnn_last.pt"))
        mlflow.pytorch.log_model(model, "faster_rcnn_model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/faster_rcnn.yaml")
    main(parser.parse_args())
