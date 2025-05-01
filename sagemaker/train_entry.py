"""SageMaker training entry point."""
import os
import sys
import json
import argparse
import subprocess

# SageMaker injects hyperparameters via SM_HP_* env vars or /opt/ml/input/config/hyperparameters.json
HP_PATH = "/opt/ml/input/config/hyperparameters.json"
MODEL_DIR = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
CHANNEL_TRAIN = os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train")
CHANNEL_VAL   = os.environ.get("SM_CHANNEL_VAL",   "/opt/ml/input/data/val")


def load_hyperparams() -> dict:
    if os.path.exists(HP_PATH):
        with open(HP_PATH) as f:
            return {k: v for k, v in json.load(f).items()}
    return {}


def main():
    hp = load_hyperparams()
    model_type  = hp.get("model_type", "faster_rcnn")
    epochs      = int(hp.get("epochs", 30))
    batch_size  = int(hp.get("batch_size", 8))
    lr          = float(hp.get("lr", 0.001))
    num_classes = int(hp.get("num_classes", 4))
    mlflow_uri  = hp.get("mlflow_tracking_uri", "")

    config = {
        "data_dir":       CHANNEL_TRAIN,
        "checkpoint_dir": MODEL_DIR,
        "num_classes":    num_classes,
        "epochs":         epochs,
        "batch_size":     batch_size,
        "lr":             lr,
        "pretrained":     True,
        "experiment_name": "cabin_eye_sagemaker",
    }
    if mlflow_uri:
        config["mlflow_tracking_uri"] = mlflow_uri

    config_path = "/tmp/sm_config.yaml"
    import yaml
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    script_map = {
        "faster_rcnn": "src/training/train_faster_rcnn.py",
        "retinanet":   "src/training/train_retinanet.py",
    }
    script = script_map.get(model_type, script_map["faster_rcnn"])
    subprocess.run([sys.executable, script, "--config", config_path], check=True)


if __name__ == "__main__":
    main()
