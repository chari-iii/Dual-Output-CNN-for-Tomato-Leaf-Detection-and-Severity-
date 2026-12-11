"""Dual-output ResNet-50 architecture for tomato disease classification and severity regression."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import v2


class DualOutputResNet50(nn.Module):
    """Single ResNet-50 backbone with disease classification and optional severity regression heads."""

    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.3,
        pretrained: bool = True,
        dual_head: bool = True,
    ) -> None:
        super().__init__()
        self.dual_head = dual_head

        # Training-only augmentations applied inside the model on [0, 1] RGB tensors
        self.augment = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomAffine(degrees=18.0, scale=(0.85, 1.15)),
            v2.ColorJitter(brightness=0.15, contrast=0.15),
        ])

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.dropout = nn.Dropout(p=dropout)
        self.disease_head = nn.Linear(in_features, num_classes)
        self.severity_head = (
            nn.Sequential(
                nn.Linear(in_features, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
            if dual_head
            else None
        )

    def freeze_backbone(self) -> None:
        """Freeze all ResNet-50 backbone parameters (Stage 1)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_last_backbone_layers(self, n_layers: int = 30) -> tuple[int, int]:
        """Unfreeze the last n_layers leaf modules of the backbone (Stage 2)."""
        self.freeze_backbone()
        leaves = [
            m for m in self.backbone.modules()
            if len(list(m.children())) == 0 and not isinstance(m, nn.Identity)
        ]
        target_leaves = leaves[-n_layers:]
        for mod in target_leaves:
            for param in mod.parameters():
                param.requires_grad = True
        trainable_params = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        return len(target_leaves), trainable_params

    def train(self, mode: bool = True):
        """Keep frozen backbone BatchNorm layers in eval mode (matches Keras trainable=False)."""
        super().train(mode)
        if mode:
            for mod in self.backbone.modules():
                if isinstance(mod, nn.BatchNorm2d) and not any(p.requires_grad for p in mod.parameters()):
                    mod.eval()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass expecting float32 RGB images in [0, 1] of shape (B, 3, 224, 224)."""
        # Run augmentation and normalization in float32 for numerical stability under AMP
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            if self.training:
                x = self.augment(x).clamp(0.0, 1.0)
            x = (x - self.mean) / self.std

        features = self.dropout(self.backbone(x))
        disease_logits = self.disease_head(features)
        severity = self.severity_head(features).squeeze(-1) if self.severity_head is not None else None
        return disease_logits, severity
