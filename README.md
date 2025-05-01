# Cabin Eye

Multi-model object detection benchmark for in-cabin occupancy sensing, comparing Faster R-CNN, RetinaNet, YOLOv8, and EfficientDet on the SVIRO dataset with MLflow tracking and SageMaker training support.

## Overview

- **6-model benchmark** — Faster R-CNN, RetinaNet, YOLOv8n/s, EfficientDet-D0/D2
- **SVIRO dataset** — in-vehicle seat occupancy with adult/child/infant/no-person classes
- **MLflow tracking** — loss curves, mAP metrics, model registry with staging/production transitions
- **SageMaker** — parameterized training jobs on `ml.g4dn.xlarge` with S3 data channels
- **COCO evaluation** — mAP@50 and mAP@50:95; per-class confusion matrices
- **Results** — CSV comparison table across all models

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
