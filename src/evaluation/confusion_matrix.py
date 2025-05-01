"""Per-class confusion matrix from COCO-format predictions."""
import numpy as np
import matplotlib.pyplot as plt
from typing import List


def box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (a1 + a2 - inter + 1e-6)


def compute_confusion_matrix(predictions: List[dict], targets: List[dict],
                              num_classes: int, iou_thresh: float = 0.5) -> np.ndarray:
    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)

    for pred, tgt in zip(predictions, targets):
        gt_boxes  = tgt["boxes"].numpy() if hasattr(tgt["boxes"], "numpy") else np.array(tgt["boxes"])
        gt_labels = tgt["labels"].numpy() if hasattr(tgt["labels"], "numpy") else np.array(tgt["labels"])
        pr_boxes  = pred["boxes"].numpy() if hasattr(pred["boxes"], "numpy") else np.array(pred["boxes"])
        pr_labels = pred["labels"].numpy() if hasattr(pred["labels"], "numpy") else np.array(pred["labels"])
        pr_scores = pred["scores"].numpy() if hasattr(pred["scores"], "numpy") else np.array(pred.get("scores", []))

        matched_gt = set()
        for pi, (pb, pl) in enumerate(zip(pr_boxes, pr_labels)):
            best_iou, best_gi = 0.0, -1
            for gi, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
                if gi in matched_gt:
                    continue
                iou = box_iou(pb, gb)
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_iou >= iou_thresh:
                matched_gt.add(best_gi)
                gt_cls = int(gt_labels[best_gi]) - 1
                pr_cls = int(pl) - 1
                matrix[gt_cls, pr_cls] += 1
            else:
                matrix[num_classes, int(pl) - 1] += 1

        for gi in range(len(gt_boxes)):
            if gi not in matched_gt:
                matrix[int(gt_labels[gi]) - 1, num_classes] += 1

    return matrix


def plot_confusion_matrix(matrix: np.ndarray, class_names: List[str], out_path: str):
    labels = class_names + ["background"]
    fig, ax = plt.subplots(figsize=(len(labels), len(labels)))
    im = ax.imshow(matrix, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground Truth")
    ax.set_title("Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")
