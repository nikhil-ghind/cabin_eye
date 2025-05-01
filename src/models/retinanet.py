import torchvision
from torchvision.models.detection import retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
import torch.nn as nn


def build_retinanet(num_classes: int, pretrained: bool = True) -> torchvision.models.detection.RetinaNet:
    weights = RetinaNet_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = retinanet_resnet50_fpn(weights=weights)
    in_channels = model.head.classification_head.conv[0][0].in_channels
    num_anchors = model.head.classification_head.num_anchors
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels, num_anchors, num_classes
    )
    return model
