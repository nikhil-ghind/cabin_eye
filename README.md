# Cabin Eye

Multi-model object detection benchmark for in-cabin occupancy sensing, comparing Faster R-CNN, RetinaNet, YOLOv8, and EfficientDet on the SVIRO dataset with MLflow tracking and SageMaker training support.

## Overview

- **6-model benchmark** — Faster R-CNN, RetinaNet, YOLOv8n/s, EfficientDet-D0/D2
- **SVIRO dataset** — in-vehicle seat occupancy with adult/child/infant/no-person classes
- **MLflow tracking** — loss curves, mAP metrics, model registry with staging/production transitions
- **SageMaker** — parameterized training jobs on `ml.g4dn.xlarge` with S3 data channels
- **COCO evaluation** — mAP@50 and mAP@50:95; per-class confusion matrices
- **Results** — CSV comparison table across all models

## Architecture

```mermaid
flowchart TB
    subgraph data["Data"]
        DL["data/download_sviro.py<br/>--synthetic generator or SVIRO download"]
        DS["src/training/dataset.py<br/>SVIRODataset + collate_fn<br/>COCO-style annotations"]
    end

    subgraph models["Model builders (src/models)"]
        FR["build_faster_rcnn<br/>torchvision, replaced box predictor"]
        RN["build_retinanet<br/>torchvision, replaced classification head"]
        YO["YOLOv8Wrapper<br/>ultralytics"]
        ED["build_efficientdet<br/>effdet"]
    end

    subgraph train["Training"]
        TR["src/training/trainer.py<br/>DetectionTrainer: AMP autocast,<br/>GradScaler, grad clipping at 1.0"]
        T1["train_faster_rcnn.py"]
        T2["train_retinanet.py"]
        CKPT[("Checkpoints<br/>model state dict")]
    end

    subgraph eval["Evaluation (src/evaluation)"]
        EV["evaluator.py<br/>COCOEvaluator via pycocotools"]
        CM["confusion_matrix.py<br/>IoU-matched per-class matrix"]
        CMP["compare_models.py<br/>loads each checkpoint, ranks by mAP50"]
        CSV[("results CSV<br/>one row per model")]
    end

    subgraph track["Tracking"]
        ML["MLflow<br/>params, train_loss per epoch, mAP metrics"]
        REG["model_registry.py<br/>register_model, Staging / Production"]
    end

    subgraph aws["SageMaker"]
        LAUNCH["launch_training.py<br/>PyTorch estimator, ml.g4dn.xlarge"]
        ENTRY["train_entry.py<br/>reads hyperparameters.json, S3 channels"]
    end

    DL --> DS
    DS --> T1
    DS --> T2
    FR --> T1
    RN --> T2
    T1 --> TR
    T2 --> TR
    TR --> CKPT
    TR --> ML
    CKPT --> CMP
    DS --> CMP
    CMP --> EV
    EV --> CSV
    EV --> ML
    CM -.-> CSV
    ML --> REG
    LAUNCH --> ENTRY
    ENTRY --> TR
```

`compare_models.py` currently wires only `faster_rcnn` and `retinanet` into its
`MODEL_REGISTRY`; the YOLOv8 and EfficientDet wrappers are built and trained
outside that comparison path. Any checkpoint listed in `configs/compare.yaml`
whose file is missing is skipped rather than failing the run.

## Tech Stack

Python 3.11 · PyTorch · torchvision · Ultralytics YOLOv8 · effdet · MLflow · SageMaker · pycocotools

## Quickstart

```bash
pip install -r requirements.txt

# Generate synthetic data (or download SVIRO)
python data/download_sviro.py --synthetic --out_dir data/sviro --num_images 500

# Train models
python -m src.training.train_faster_rcnn --config configs/faster_rcnn.yaml
python -m src.training.train_retinanet   --config configs/retinanet.yaml

# Compare all models
mkdir -p results
python -m src.evaluation.compare_models --config configs/compare.yaml

# Run tests
pytest tests/

# SageMaker training
python sagemaker/launch_training.py --model_type faster_rcnn --s3_bucket my-bucket
```

## Test

```bash
pytest tests/                           # unit tests for dataset, evaluator, trainer
python -m src.evaluation.compare_models --config configs/compare.yaml
```

End-to-end: generate synthetic data, train one model (`train_faster_rcnn`), then run `compare_models` and confirm the CSV + MLflow run contain mAP entries.

## Evaluation (object detection)

Computed by `src/evaluation/evaluator.py` (pycocotools) and `compare_models.py`:

- **mAP@50** and **mAP@50:95** — primary COCO metrics across all classes (adult / child / infant / no-person).
- **Per-class AP** and **per-class IoU** — surface failure modes (e.g. infant recall drop).
- **Precision / recall curves** at varying IoU thresholds.
- **Confusion matrix** — `confusion_matrix.py` for class-level mistakes.
- **Latency / FPS** per model (forward pass on `ml.g4dn.xlarge`) — logged to MLflow alongside accuracy for accuracy-vs-speed trade-off.

## Architecture

```
SVIRO dataset → SVIRODataset (COCO format)
    → Faster R-CNN (ResNet-50 FPN)   ┐
    → RetinaNet (ResNet-50 FPN)      ├── DetectionTrainer → MLflow
    → YOLOv8 (ultralytics)           │
    → EfficientDet-D0 (effdet)       ┘
    → COCOEvaluator → mAP@50, mAP@50:95
    → compare_models → CSV + MLflow comparison run
```

## Project Structure

```
cabin_eye/
├── data/               # download_sviro.py
├── src/
│   ├── models/         # faster_rcnn, retinanet, yolov8_wrapper, efficientdet_wrapper
│   ├── training/       # dataset.py, trainer.py, train_*.py
│   ├── evaluation/     # evaluator.py, compare_models.py, confusion_matrix.py
│   └── utils/          # mlflow_utils.py, model_registry.py
├── sagemaker/          # train_entry.py, launch_training.py
├── configs/            # YAML per model + compare.yaml
└── tests/              # pytest suite
```
