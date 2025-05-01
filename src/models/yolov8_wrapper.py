"""Thin wrapper around ultralytics YOLOv8 for unified training/eval interface."""
from ultralytics import YOLO


class YOLOv8Wrapper:
    def __init__(self, model_size: str = "n", num_classes: int = 4):
        self.model_size = model_size
        self.num_classes = num_classes
        self.model = YOLO(f"yolov8{model_size}.pt")

    def train(self, data_yaml: str, epochs: int = 50, imgsz: int = 640,
              batch: int = 16, project: str = "runs", name: str = "yolov8"):
        return self.model.train(
            data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch,
            project=project, name=name, nc=self.num_classes,
        )

    def val(self, data_yaml: str):
        return self.model.val(data=data_yaml)

    def export(self, format: str = "onnx"):
        return self.model.export(format=format)
