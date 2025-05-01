import os
import mlflow
import mlflow.pytorch
from typing import Any


def setup_mlflow(experiment_name: str, tracking_uri: str = None):
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_config(cfg: dict):
    flat = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat[f"{k}.{kk}"] = vv
        else:
            flat[k] = v
    mlflow.log_params(flat)


def log_model_summary(model, input_size: tuple = None):
    try:
        from torchinfo import summary
        if input_size:
            s = summary(model, input_size=input_size, verbose=0)
            mlflow.log_param("total_params", s.total_params)
            mlflow.log_param("trainable_params", s.trainable_params)
    except ImportError:
        pass
