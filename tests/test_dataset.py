import os
import json
import tempfile
import numpy as np
import pytest
from PIL import Image
from torch.utils.data import DataLoader

from src.training.dataset import SVIRODataset, collate_fn


def make_synthetic_dataset(root: str, n: int = 10):
    for split in ("train", "val"):
        os.makedirs(f"{root}/images/{split}", exist_ok=True)
    os.makedirs(f"{root}/annotations", exist_ok=True)

    for split, count in [("train", n), ("val", max(1, n // 5))]:
        images_meta = []
        anns = []
        for i in range(count):
            fname = f"{i:05d}.jpg"
            arr = np.zeros((64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(f"{root}/images/{split}/{fname}")
            images_meta.append({"id": i, "file_name": fname, "width": 64, "height": 64})
            anns.append({
                "id": i, "image_id": i, "category_id": 1,
                "bbox": [5, 5, 20, 20], "area": 400, "iscrowd": 0,
            })
        coco = {
            "info": {}, "licenses": [],
            "categories": [{"id": 1, "name": "adult"}, {"id": 2, "name": "child"}],
            "images": images_meta,
            "annotations": anns,
        }
        with open(f"{root}/annotations/instances_{split}.json", "w") as f:
            json.dump(coco, f)


def test_dataset_len():
    with tempfile.TemporaryDirectory() as tmp:
        make_synthetic_dataset(tmp, 10)
        ds = SVIRODataset(tmp, "train")
        assert len(ds) == 10


def test_dataset_getitem_shapes():
    with tempfile.TemporaryDirectory() as tmp:
        make_synthetic_dataset(tmp, 5)
        ds = SVIRODataset(tmp, "train")
        img, target = ds[0]
        assert img.shape[0] == 3
        assert "boxes" in target and "labels" in target


def test_collate_fn():
    with tempfile.TemporaryDirectory() as tmp:
        make_synthetic_dataset(tmp, 4)
        ds = SVIRODataset(tmp, "train")
        loader = DataLoader(ds, batch_size=2, collate_fn=collate_fn)
        images, targets = next(iter(loader))
        assert len(images) == 2
        assert len(targets) == 2
