"""Load checkpoints for all models, run COCO eval, print comparison table."""
import argparse
import os
import yaml
import torch
from torch.utils.data import DataLoader
import mlflow
import pandas as pd

from src.models import build_faster_rcnn, build_retinanet
from src.training.dataset import SVIRODataset, collate_fn
from src.evaluation.evaluator import evaluate_model


MODEL_REGISTRY = {
    "faster_rcnn": build_faster_rcnn,
    "retinanet":   build_retinanet,
}


def load_model(name: str, checkpoint: str, num_classes: int):
    builder = MODEL_REGISTRY[name]
    model = builder(num_classes, pretrained=False)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state["model"])
    return model


def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_ds = SVIRODataset(cfg["data_dir"], "val")
    val_loader = DataLoader(val_ds, batch_size=4, collate_fn=collate_fn, num_workers=2)
    ann_file = os.path.join(cfg["data_dir"], "annotations", "instances_val.json")

    rows = []
    for model_name, ckpt_path in cfg["checkpoints"].items():
        if not os.path.exists(ckpt_path):
            print(f"Skipping {model_name}: checkpoint not found at {ckpt_path}")
            continue
        print(f"Evaluating {model_name} ...")
        model = load_model(model_name, ckpt_path, cfg["num_classes"] + 1)
        metrics = evaluate_model(model, val_loader, ann_file, device)
        rows.append({"model": model_name, **metrics})

    df = pd.DataFrame(rows).sort_values("mAP50", ascending=False)
    print("\n=== Model Comparison ===")
    print(df.to_string(index=False))

    if not args.no_mlflow:
        mlflow.set_experiment(cfg.get("experiment_name", "cabin_eye"))
        with mlflow.start_run(run_name="comparison"):
            for _, row in df.iterrows():
                mlflow.log_metrics({f"{row['model']}_mAP50": row["mAP50"],
                                    f"{row['model']}_mAP50_95": row["mAP50_95"]})
    df.to_csv("results/model_comparison.csv", index=False)
    print("Saved results/model_comparison.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/compare.yaml")
    parser.add_argument("--no_mlflow", action="store_true")
    main(parser.parse_args())
