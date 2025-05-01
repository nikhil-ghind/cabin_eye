import os
import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class SVIRODataset(Dataset):
    """COCO-format dataset for SVIRO cabin occupancy detection."""

    def __init__(self, root: str, split: str = "train", transforms=None):
        self.root = root
        self.split = split
        self.transforms = transforms

        ann_path = os.path.join(root, "annotations", f"instances_{split}.json")
        with open(ann_path) as f:
            coco = json.load(f)

        self.images = {img["id"]: img for img in coco["images"]}
        self.categories = {c["id"]: c["name"] for c in coco["categories"]}

        self.img_ids = [img["id"] for img in coco["images"]]
        self.annotations: dict[int, list] = {img_id: [] for img_id in self.img_ids}
        for ann in coco["annotations"]:
            self.annotations[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        meta = self.images[img_id]
        img_path = os.path.join(self.root, "images", self.split, meta["file_name"])
        image = Image.open(img_path).convert("RGB")

        anns = self.annotations[img_id]
        boxes, labels = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        target = {
            "boxes":  torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.int64)   if labels else torch.zeros((0,), dtype=torch.int64),
            "image_id": torch.tensor([img_id]),
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        else:
            image = TF.to_tensor(image)

        return image, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
