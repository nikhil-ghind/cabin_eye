"""EfficientDet via effdet library (Ross Wightman's implementation)."""
import torch
from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain


def build_efficientdet(num_classes: int, compound_coef: int = 0,
                        pretrained: bool = True) -> DetBenchTrain:
    config = get_efficientdet_config(f"tf_efficientdet_d{compound_coef}")
    config.num_classes = num_classes
    config.image_size = [512, 512]

    model = EfficientDet(config, pretrained_backbone=pretrained)
    if not pretrained:
        model.reset_head(num_classes=num_classes)

    return DetBenchTrain(model, config)
