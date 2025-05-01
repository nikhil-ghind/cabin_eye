"""Download SVIRO dataset subset and convert to COCO format."""
import os
import json
import argparse
import urllib.request
import zipfile
from pathlib import Path


SVIRO_URL = "https://sviro.kl.dfki.de/"


def create_coco_stub(image_dir: str, out_json: str, class_names: list[str]):
    """Create a minimal valid COCO annotation from images with no annotations."""
    images = []
    for i, fname in enumerate(sorted(Path(image_dir).glob("*.jpg"))):
        images.append({"id": i, "file_name": fname.name, "width": 1920, "height": 1080})

    coco = {
        "info": {"description": "SVIRO cabin dataset", "version": "1.0"},
        "licenses": [],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(class_names)],
        "images": images,
        "annotations": [],
    }
    with open(out_json, "w") as f:
        json.dump(coco, f, indent=2)
    print(f"Wrote {out_json} with {len(images)} images")


def generate_synthetic_coco(out_dir: str, num_images: int = 200):
    """Generate a synthetic COCO-format dataset for testing when SVIRO is unavailable."""
    import numpy as np
    from PIL import Image

    classes = ["adult", "child", "infant", "no_person"]
    os.makedirs(out_dir + "/images/train", exist_ok=True)
    os.makedirs(out_dir + "/images/val", exist_ok=True)
    os.makedirs(out_dir + "/annotations", exist_ok=True)

    for split, n in [("train", int(num_images * 0.8)), ("val", int(num_images * 0.2))]:
        annotations = []
        images_meta = []
        ann_id = 0
        for img_id in range(n):
            w, h = 640, 480
            arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            fname = f"{img_id:05d}.jpg"
            Image.fromarray(arr).save(f"{out_dir}/images/{split}/{fname}")
            images_meta.append({"id": img_id, "file_name": fname, "width": w, "height": h})

            num_ann = np.random.randint(0, 3)
            for _ in range(num_ann):
                x1, y1 = np.random.randint(0, w - 50), np.random.randint(0, h - 50)
                bw = np.random.randint(30, 100)
                bh = np.random.randint(30, 150)
                cat_id = np.random.randint(1, len(classes) + 1)
                annotations.append({
                    "id": ann_id, "image_id": img_id, "category_id": cat_id,
                    "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0,
                })
                ann_id += 1

        coco = {
            "info": {}, "licenses": [],
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(classes)],
            "images": images_meta,
            "annotations": annotations,
        }
        with open(f"{out_dir}/annotations/instances_{split}.json", "w") as f:
            json.dump(coco, f, indent=2)
        print(f"Generated {n} synthetic {split} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="data/sviro")
    parser.add_argument("--synthetic", action="store_true",
                        help="Generate synthetic data instead of downloading SVIRO")
    parser.add_argument("--num_images", type=int, default=200)
    args = parser.parse_args()
    if args.synthetic:
        generate_synthetic_coco(args.out_dir, args.num_images)
    else:
        print(f"Please download SVIRO from {SVIRO_URL} and place in {args.out_dir}")
