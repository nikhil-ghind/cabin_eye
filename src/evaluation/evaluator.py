"""COCO mAP evaluator wrapping pycocotools."""
import torch
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json


class COCOEvaluator:
    def __init__(self, ann_file: str):
        self.coco_gt = COCO(ann_file)
        self.results = []

    def update(self, images, predictions):
        for img_meta, pred in zip(images, predictions):
            img_id = int(img_meta) if not isinstance(img_meta, dict) else img_meta["image_id"]
            boxes  = pred["boxes"].cpu().numpy()
            scores = pred["scores"].cpu().numpy()
            labels = pred["labels"].cpu().numpy()

            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box
                self.results.append({
                    "image_id": img_id,
                    "category_id": int(label),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(score),
                })

    def evaluate(self) -> dict:
        if not self.results:
            return {"mAP50": 0.0, "mAP50_95": 0.0}

        coco_dt = self.coco_gt.loadRes(self.results)
        coco_eval = COCOeval(self.coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        return {
            "mAP50_95": float(coco_eval.stats[0]),
            "mAP50":    float(coco_eval.stats[1]),
        }

    def reset(self):
        self.results = []


@torch.no_grad()
def evaluate_model(model, loader: DataLoader, ann_file: str, device: str) -> dict:
    model.eval()
    evaluator = COCOEvaluator(ann_file)

    for images, targets in loader:
        images = [img.to(device) for img in images]
        preds = model(images)
        img_ids = [int(t["image_id"].item()) for t in targets]
        evaluator.update(img_ids, preds)

    return evaluator.evaluate()
