"""Catalogue of the frozen backbones compared in the paper and their uniform construction.

Every backbone is used frozen and returns one vector per image. All of them receive the same input,
Resize(256) + CenterCrop(224); only the normalization statistics are specific to each backbone.
Vision transformers are summarized as [CLS ; mean of patch tokens], excluding register tokens.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class BackboneSpec:
    name: str                 # short key, also the name of the feature file
    source: str               # "torchvision" | "timm"
    model_id: Optional[str]   # timm identifier (None for the torchvision ConvNeXt)
    licence: str
    pool: str = "default"     # "default" (model's own pooling) | "cls+avg" (ViT)
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD


BACKBONES = {
    s.name: s
    for s in [
        BackboneSpec("convnext_tiny_in1k", "torchvision", None, "BSD-3-Clause"),
        BackboneSpec("convnext_tiny_in22k", "timm", "convnext_tiny.fb_in22k_ft_in1k", "Apache-2.0"),
        BackboneSpec("dinov2_vits14_reg", "timm", "vit_small_patch14_reg4_dinov2.lvd142m", "Apache-2.0",
                     pool="cls+avg"),
        BackboneSpec("dinov2_vitb14_reg", "timm", "vit_base_patch14_reg4_dinov2.lvd142m", "Apache-2.0",
                     pool="cls+avg"),
        BackboneSpec("siglip2_vitb16", "timm", "vit_base_patch16_siglip_224.v2_webli", "Apache-2.0",
                     mean=SIGLIP_MEAN, std=SIGLIP_STD),
        BackboneSpec("dinov3_convnext_tiny", "timm", "convnext_tiny.dinov3_lvd1689m", "DINOv3 License"),
        BackboneSpec("dinov3_vits16", "timm", "vit_small_patch16_dinov3.lvd1689m", "DINOv3 License",
                     pool="cls+avg"),
        BackboneSpec("dinov3_vitb16", "timm", "vit_base_patch16_dinov3.lvd1689m", "DINOv3 License",
                     pool="cls+avg"),
    ]
}
DEPLOYED = "dinov2_vits14_reg"
BASELINE = "convnext_tiny_in1k"


class _TimmFeatures(nn.Module):
    """Wraps a timm model so that it returns one vector per image."""

    def __init__(self, model: nn.Module, pool: str):
        super().__init__()
        self.model = model
        self.pool = pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool == "default":
            return self.model(x)  # num_classes=0 -> output of the model's pooling
        tokens = self.model.forward_features(x)  # [B, N, D], already normalized
        n_prefix = getattr(self.model, "num_prefix_tokens", 1)
        return torch.cat([tokens[:, 0], tokens[:, n_prefix:].mean(dim=1)], dim=1)


def build_transform(spec: BackboneSpec, img_size: int = 224) -> Callable:
    return transforms.Compose([
        transforms.Resize(round(img_size / 0.875)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=spec.mean, std=spec.std),
    ])


def _convnext_tiny_in1k() -> nn.Module:
    """torchvision ConvNeXt Tiny (ImageNet-1k): output of avgpool + LayerNorm + Flatten (768-d)."""
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(model.classifier[0], model.classifier[1])
    return model


def build_backbone(name: str, img_size: int = 224) -> nn.Module:
    spec = BACKBONES[name]
    if spec.source == "torchvision":
        model = _convnext_tiny_in1k()
    else:
        import timm
        kwargs = {"pretrained": True, "num_classes": 0}
        if "vit_" in spec.model_id:
            kwargs["img_size"] = img_size  # DINOv2 defaults to 518 px; timm interpolates the pos-embed
        model = _TimmFeatures(timm.create_model(spec.model_id, **kwargs), spec.pool)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
