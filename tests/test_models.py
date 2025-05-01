import torch
import pytest
from src.models.faster_rcnn import build_faster_rcnn
from src.models.retinanet import build_retinanet


@pytest.fixture
def sample_images():
    return [torch.rand(3, 512, 512), torch.rand(3, 512, 512)]


def test_faster_rcnn_forward_eval(sample_images):
    model = build_faster_rcnn(num_classes=5, pretrained=False)
    model.eval()
    with torch.no_grad():
        preds = model(sample_images)
    assert len(preds) == 2
    for pred in preds:
        assert "boxes" in pred and "scores" in pred and "labels" in pred


def test_retinanet_forward_eval(sample_images):
    model = build_retinanet(num_classes=4, pretrained=False)
    model.eval()
    with torch.no_grad():
        preds = model(sample_images)
    assert len(preds) == 2
    for pred in preds:
        assert "boxes" in pred and "scores" in pred and "labels" in pred


def test_faster_rcnn_output_types(sample_images):
    model = build_faster_rcnn(num_classes=5, pretrained=False)
    model.eval()
    with torch.no_grad():
        preds = model(sample_images)
    pred = preds[0]
    assert pred["boxes"].dtype == torch.float32
    assert pred["labels"].dtype == torch.int64
    assert pred["scores"].dtype == torch.float32
