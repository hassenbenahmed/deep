"""
Model definition for Brain Metastasis Classification.
Pretrained ResNet18 adapted for binary classification.
"""

import torch
import torch.nn as nn
from torchvision import models


def build_model(pretrained: bool = True, freeze_features: bool = True) -> nn.Module:
    """
    Build a ResNet18 model for binary classification.

    Args:
        pretrained: Use ImageNet pretrained weights.
        freeze_features: If True, freeze all layers except the final FC.

    Returns:
        Modified ResNet18 with single-output head.
    """
    if pretrained:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        print("[INFO] Loaded pretrained ResNet18 (ImageNet)")
    else:
        model = models.resnet18(weights=None)
        print("[INFO] Loaded ResNet18 (random weights)")

    # Freeze feature extractor
    if freeze_features:
        for param in model.parameters():
            param.requires_grad = False
        print("[INFO] Feature extractor layers frozen")

    # Replace final fully-connected layer for binary classification + Dropout pour contrer l'Overfitting
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, 1)
    )
    print(f"[INFO] Replaced FC layer: {in_features} -> Dropout(0.5) -> 1 (binary)")

    return model
