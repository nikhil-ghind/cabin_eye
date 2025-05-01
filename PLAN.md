# Cabin Eye

## Project Overview

A multi-model object detection benchmark on the SVIRO synthetic vehicle interior dataset for classifying seat occupancy status. Evaluates and compares six detection architectures (Faster R-CNN, YOLOv8, YOLOX, RetinaNet, EfficientDet, custom variants) with the best result achieving 55.70% mAP@50 using Faster R-CNN. Applications include autonomous vehicle safety systems and child presence detection.

**Key Goals:**
- Benchmark multiple object detection models on the SVIRO dataset
- Classify seat occupancy: empty, adult, child seat (rear-facing/forward-facing), child
- Achieve best possible mAP@50 through architecture comparison and hyperparameter tuning
- Train on GPU (CUDA) with experiment tracking via MLflow
- Scalable training on AWS SageMaker for larger experiments
- Comprehensive evaluation with per-class metrics, confusion matrices, and qualitative analysis

## Tech Stack

- Python 3.10+
- PyTorch 2.1+ (CUDA 12.x)
- YOLOv8 (ultralytics 8.x)
- YOLOX (official repo)
- Faster R-CNN, RetinaNet (torchvision 0.16+)
- EfficientDet (efficientdet-pytorch or timm)
- MLflow 2.x (experiment tracking)
- AWS SageMaker (distributed training)
- OpenCV, Albumentations (data augmentation)
- COCO evaluation API (pycocotools)
- Matplotlib, Seaborn (visualization)

## Architecture Overview

```
[SVIRO Dataset]
     |
     v
[Data Pipeline]
  - Download & organize
  - Convert annotations to COCO format
  - Train/val/test splits
  - Augmentation pipeline
     |
     v
[Model Training Loop] (per architecture)
  - Faster R-CNN (ResNet-50-FPN, ResNet-101-FPN)
  - YOLOv8 (yolov8n, yolov8s, yolov8m)
  - YOLOX (yolox-s, yolox-m)
  - RetinaNet (ResNet-50-FPN)
  - EfficientDet (D0, D1, D2)
     |
     v
[Evaluation Pipeline]
  - mAP@50, mAP@50:95
  - Per-class AP
  - Confusion matrix
  - Inference speed (FPS)
     |
     v
[MLflow Experiment Tracking]
     |
     v
[Results Analysis & Visualization]
```

---

## Phase 1: Dataset Preparation

**Goal:** Download, organize, and convert the SVIRO dataset into a standardized format for all models.

### Tasks

1. Create `data/download_sviro.py`:
   - Script to download SVIRO dataset from the official source.
   - Extract to `data/raw/sviro/`.
   - Verify file integrity (checksums if available).
   - Print dataset statistics: number of images, classes, annotation counts.

2. Create `data/explore_dataset.py`:
   - Load and analyze the raw SVIRO annotations.
   - Print: total images, images per vehicle type, class distribution (empty, adult, child_seat_rf, child_seat_ff, child).
   - Visualize sample images with annotations overlaid.
   - Save distribution plots to `outputs/dataset_analysis/`.

3. Create `data/convert_to_coco.py`:
   - Convert SVIRO annotations to COCO JSON format.
   - Output: `data/processed/annotations/train.json`, `val.json`, `test.json`.
   - COCO format: { images: [{id, file_name, width, height}], annotations: [{id, image_id, category_id, bbox: [x,y,w,h], area, iscrowd}], categories: [{id, name}] }.
   - Category mapping: 0=empty, 1=adult, 2=child_seat_rf, 3=child_seat_ff, 4=child.

4. Create `data/convert_to_yolo.py`:
   - Convert annotations to YOLO format (one .txt per image).
   - Format: `class_id center_x center_y width height` (normalized 0-1).
   - Output directory: `data/processed/yolo/train/images/`, `data/processed/yolo/train/labels/`, same for val/test.
   - Create `data/processed/yolo/dataset.yaml` for Ultralytics:
     - path, train, val, test, nc (number of classes), names.

5. Create `data/split_dataset.py`:
   - Split into train (70%), val (15%), test (15%) with stratification by class distribution.
   - Ensure no data leakage (same vehicle instance not in both train and val).
   - Save split indices to `data/processed/splits.json`.

6. Create `src/data/augmentation.py`:
   - Albumentations augmentation pipeline:
     - Training: RandomBrightnessContrast, HorizontalFlip, RandomGamma, GaussNoise, CLAHE, RandomResizedCrop, Normalize.
     - Validation/Test: Resize, Normalize only.
   - Function: `get_train_transforms(img_size=640) -> A.Compose`.
   - Function: `get_val_transforms(img_size=640) -> A.Compose`.

7. Create `src/data/dataset.py`:
   - Class `SVIRODataset(torch.utils.data.Dataset)`:
     - Loads images and COCO annotations.
     - Applies augmentation transforms.
     - Returns (image_tensor, target_dict) where target_dict has boxes, labels, image_id.
     - Handles both COCO and YOLO format based on config.

8. Create `tests/test_dataset.py`:
   - Test dataset loads correctly.
   - Test augmentation produces valid bounding boxes (no out-of-bounds).
   - Test COCO and YOLO format conversions are consistent.

---

## Phase 2: Faster R-CNN Implementation

**Goal:** Train and evaluate Faster R-CNN as the primary baseline model.

### Tasks

1. Create `src/models/faster_rcnn.py`:
   - Function: `build_faster_rcnn(num_classes, backbone='resnet50', pretrained=True) -> nn.Module`:
     - Use `torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)`.
     - Replace head: `FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, num_classes)`.
     - Support backbones: resnet50, resnet101, mobilenet_v3.
   - Function: `build_faster_rcnn_custom(num_classes, backbone, anchor_sizes, aspect_ratios)`:
     - Custom anchor configuration tuned for vehicle interior (smaller objects).

2. Create `src/training/trainer.py`:
   - Class `DetectionTrainer`:
     - Constructor: model, train_loader, val_loader, optimizer, scheduler, config, mlflow_run.
     - Method: `train(num_epochs)`:
       - Training loop: forward pass, compute loss, backward, optimizer step.
       - Validation every N epochs.
       - Log to MLflow: train_loss, val_mAP, val_mAP_50, learning_rate per epoch.
       - Save best model checkpoint (by val_mAP_50).
       - Early stopping with patience.
     - Method: `validate() -> dict`:
       - Run COCO evaluation using pycocotools.
       - Return mAP, mAP_50, per-class AP.

3. Create `src/training/train_faster_rcnn.py`:
   - Script entry point for Faster R-CNN training.
   - Parse args: --backbone, --epochs, --batch-size, --lr, --img-size, --experiment-name.
   - Set up dataset, dataloaders, model, optimizer (SGD with momentum), LR scheduler (StepLR or CosineAnnealing).
   - Initialize MLflow run.
   - Train and evaluate.
   - Command: `python src/training/train_faster_rcnn.py --backbone resnet50 --epochs 50 --batch-size 8 --lr 0.005`.

4. Create `configs/faster_rcnn_r50.yaml`:
   - backbone: resnet50, pretrained: true, num_classes: 5, img_size: 640, batch_size: 8, epochs: 50, lr: 0.005, momentum: 0.9, weight_decay: 0.0005, lr_scheduler: step, step_size: 15, gamma: 0.1, anchor_sizes: [[32,64,128,256,512]], aspect_ratios: [[0.5,1.0,2.0]].

5. Create `configs/faster_rcnn_r101.yaml`:
   - Same as above but backbone: resnet101, batch_size: 4 (larger model).

---

## Phase 3: YOLO Models (YOLOv8, YOLOX)

**Goal:** Train YOLOv8 and YOLOX variants for comparison.

### Tasks

1. Create `src/training/train_yolov8.py`:
   - Uses Ultralytics API:
     ```python
     from ultralytics import YOLO
     model = YOLO('yolov8s.pt')
     results = model.train(data='data/processed/yolo/dataset.yaml', epochs=100, imgsz=640, batch=16, ...)
     ```
   - Variants to train: yolov8n (nano), yolov8s (small), yolov8m (medium).
   - Log results to MLflow by parsing Ultralytics output.
   - Command: `python src/training/train_yolov8.py --model yolov8s --epochs 100 --batch-size 16`.

2. Create `configs/yolov8_s.yaml`:
   - model: yolov8s, img_size: 640, batch_size: 16, epochs: 100, optimizer: AdamW, lr0: 0.001, augment: true, mosaic: 1.0, mixup: 0.1, patience: 20.

3. Create `src/training/train_yolox.py`:
   - Clone or install YOLOX.
   - Create custom YOLOX experiment config for SVIRO dataset.
   - Train yolox-s and yolox-m variants.
   - Command: `python src/training/train_yolox.py --model yolox-s --epochs 100 --batch-size 16`.

4. Create `src/models/yolox_exp.py`:
   - Custom YOLOX Exp class:
     - Override `get_data_loader()` to load SVIRO dataset.
     - Override `get_eval_loader()` for validation.
     - Set num_classes, input_size, data paths.

---

## Phase 4: RetinaNet and EfficientDet

**Goal:** Train RetinaNet and EfficientDet models.

### Tasks

1. Create `src/models/retinanet.py`:
   - Function: `build_retinanet(num_classes, backbone='resnet50', pretrained=True) -> nn.Module`:
     - Use `torchvision.models.detection.retinanet_resnet50_fpn(pretrained=True)`.
     - Replace classification head for num_classes.

2. Create `src/training/train_retinanet.py`:
   - Similar structure to train_faster_rcnn.py.
   - Uses focal loss (built into torchvision RetinaNet).
   - Command: `python src/training/train_retinanet.py --epochs 50 --batch-size 8 --lr 0.001`.

3. Create `configs/retinanet_r50.yaml`:
   - backbone: resnet50, focal_loss_alpha: 0.25, focal_loss_gamma: 2.0, lr: 0.001, epochs: 50.

4. Create `src/models/efficientdet.py`:
   - Function: `build_efficientdet(num_classes, compound_coef=0, pretrained=True) -> nn.Module`:
     - Use efficientdet-pytorch library or timm-based implementation.
     - Support D0, D1, D2 variants.

5. Create `src/training/train_efficientdet.py`:
   - Train EfficientDet variants.
   - Command: `python src/training/train_efficientdet.py --compound-coef 1 --epochs 50 --batch-size 8`.

6. Create `configs/efficientdet_d1.yaml`:
   - compound_coef: 1, img_size: 640, batch_size: 8, epochs: 50, lr: 0.0001, optimizer: AdamW.

---

## Phase 5: Evaluation and Comparison Pipeline

**Goal:** Systematically evaluate all trained models and produce a comprehensive comparison.

### Tasks

1. Create `src/evaluation/evaluator.py`:
   - Class `ModelEvaluator`:
     - Method: `evaluate(model, test_loader, iou_thresholds=[0.5, 0.75]) -> dict`:
       - Run inference on test set.
       - Compute COCO metrics: mAP@50, mAP@50:95, mAP@75.
       - Compute per-class AP at IoU=0.5.
       - Compute AR (average recall) at different IoU thresholds.
       - Measure inference time: avg FPS, latency p50/p95.
       - Return comprehensive metrics dict.

2. Create `src/evaluation/confusion_matrix.py`:
   - Function: `compute_detection_confusion_matrix(predictions, ground_truth, iou_threshold=0.5, conf_threshold=0.5) -> np.ndarray`:
     - Match predicted boxes to ground-truth via IoU.
     - Build NxN confusion matrix (N = num_classes + 1 for background/FP).
   - Function: `plot_confusion_matrix(cm, class_names, output_path)`:
     - Seaborn heatmap with annotations.

3. Create `src/evaluation/qualitative.py`:
   - Function: `visualize_predictions(image, predictions, ground_truth, output_path)`:
     - Draw predicted boxes (green) and GT boxes (red) on image.
     - Show class labels and confidence scores.
   - Function: `generate_qualitative_report(model, test_loader, num_samples=50, output_dir)`:
     - Save visualization for best predictions, worst predictions (highest loss), and failure cases.

4. Create `src/evaluation/compare_models.py`:
   - Script that:
     - Loads all trained model checkpoints.
     - Runs evaluation on the same test set.
     - Generates comparison table: model_name, mAP@50, mAP@50:95, per-class AP, FPS, params, FLOPs.
     - Generates comparison plots: bar chart of mAP@50 per model, scatter plot of mAP vs FPS (accuracy-speed tradeoff).
     - Saves results to `outputs/comparison/`.
   - Command: `python src/evaluation/compare_models.py --checkpoint-dir checkpoints/ --test-data data/processed/`.

5. Create `src/evaluation/error_analysis.py`:
   - Function: `analyze_errors(predictions, ground_truth)`:
     - Categorize errors: false positives (background predicted as object), false negatives (missed objects), misclassifications (wrong class), localization errors (correct class, low IoU).
     - Per-class error breakdown.
     - Small vs large object performance.
   - Output error analysis report.

---

## Phase 6: MLflow Experiment Tracking

**Goal:** Set up MLflow for tracking all experiments, parameters, metrics, and artifacts.

### Tasks

1. Create `src/utils/mlflow_utils.py`:
   - Function: `setup_mlflow(experiment_name, tracking_uri='mlruns')`:
     - Set tracking URI, create experiment if not exists.
   - Function: `log_training_config(config: dict)`:
     - Log all hyperparameters as MLflow params.
   - Function: `log_epoch_metrics(epoch, metrics: dict)`:
     - Log metrics with step=epoch.
   - Function: `log_model_artifact(model, model_name)`:
     - Save model checkpoint as MLflow artifact.
   - Function: `log_evaluation_results(metrics, plots_dir)`:
     - Log final metrics and visualization artifacts.

2. Create `mlflow_config.yaml`:
   - tracking_uri: ./mlruns
   - experiment_name: sviro_seat_occupancy
   - artifact_location: ./mlruns/artifacts

3. Integrate MLflow into all training scripts:
   - Each training script starts an MLflow run.
   - Logs: hyperparameters, per-epoch train/val metrics, best model checkpoint, evaluation plots.

4. Create `src/utils/model_registry.py`:
   - Function: `register_best_model(experiment_name, metric='val_mAP_50')`:
     - Query MLflow for best run by metric.
     - Register model in MLflow Model Registry.
     - Tag as "production" or "staging".

---

## Phase 7: AWS SageMaker Training

**Goal:** Enable distributed training on AWS SageMaker for larger-scale experiments.

### Tasks

1. Create `sagemaker/train_entry.py`:
   - SageMaker-compatible entry point script.
   - Reads hyperparameters from SageMaker environment.
   - Loads data from S3 (mounted at `/opt/ml/input/data/`).
   - Runs training.
   - Saves model to `/opt/ml/model/`.

2. Create `sagemaker/launch_training.py`:
   - Script to launch SageMaker training job:
     - Configure PyTorch estimator with instance type (ml.g4dn.xlarge or ml.p3.2xlarge).
     - Set hyperparameters.
     - Point to S3 data location.
     - Launch job.
   - Command: `python sagemaker/launch_training.py --model faster_rcnn --instance ml.g4dn.xlarge`.

3. Create `sagemaker/Dockerfile.sagemaker`:
   - Custom container extending SageMaker PyTorch container.
   - Install additional dependencies (ultralytics, albumentations, etc.).

4. Create `sagemaker/upload_data.py`:
   - Script to upload processed dataset to S3.
   - Command: `python sagemaker/upload_data.py --bucket my-bucket --prefix sviro-data/`.

5. Create `requirements.txt`:
   - All Python dependencies with pinned versions: torch, torchvision, ultralytics, albumentations, pycocotools, mlflow, opencv-python, matplotlib, seaborn, boto3, sagemaker, scikit-learn, pandas, numpy.
