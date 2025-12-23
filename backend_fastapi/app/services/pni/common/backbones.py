import torch
from torchvision import models


def _load_with_torchvision(model_fn, weights_enum):
    weights = weights_enum.DEFAULT if hasattr(weights_enum, "DEFAULT") else weights_enum.IMAGENET1K_V1
    model = model_fn(weights=weights)
    model.eval()
    return model


def _load_with_hub(arch: str):
    # trust_repo=True 避免访问 GitHub API 检查，减少 403 频率
    return torch.hub.load("pytorch/vision:v0.10.0", arch, pretrained=True, trust_repo=True)


def Backbone(backbone_name: str):
    """
    Load requested backbone with ImageNet预训练权重。
    优先使用 torchvision.models，若失败再回退到 torch.hub。
    """

    try:
        if backbone_name == "R152":
            from torchvision.models import resnet152, ResNet152_Weights
            return _load_with_torchvision(resnet152, ResNet152_Weights)
        if backbone_name == "R101":
            from torchvision.models import resnet101, ResNet101_Weights
            return _load_with_torchvision(resnet101, ResNet101_Weights)
        if backbone_name == "R18":
            from torchvision.models import resnet18, ResNet18_Weights
            return _load_with_torchvision(resnet18, ResNet18_Weights)
        if backbone_name == "R34":
            from torchvision.models import resnet34, ResNet34_Weights
            return _load_with_torchvision(resnet34, ResNet34_Weights)
        if backbone_name == "R50":
            from torchvision.models import resnet50, ResNet50_Weights
            return _load_with_torchvision(resnet50, ResNet50_Weights)
        if backbone_name == "WR50":
            from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
            return _load_with_torchvision(wide_resnet50_2, Wide_ResNet50_2_Weights)
        if backbone_name == "WR101":
            from torchvision.models import wide_resnet101_2, Wide_ResNet101_2_Weights
            return _load_with_torchvision(wide_resnet101_2, Wide_ResNet101_2_Weights)
        if backbone_name == "RNX101":
            from torchvision.models import resnext101_32x8d, ResNeXt101_32X8D_Weights
            return _load_with_torchvision(resnext101_32x8d, ResNeXt101_32X8D_Weights)
        if backbone_name == "DN201":
            from torchvision.models import densenet201, DenseNet201_Weights
            return _load_with_torchvision(densenet201, DenseNet201_Weights)
    except Exception:
        pass

    hub_arch_map = {
        "R152": "resnet152",
        "R101": "resnet101",
        "R18": "resnet18",
        "R34": "resnet34",
        "R50": "resnet50",
        "WR50": "wide_resnet50_2",
        "WR101": "wide_resnet101_2",
        "RNX101": "resnext101_32x8d",
        "DN201": "densenet201",
    }
    if backbone_name in hub_arch_map:
        return _load_with_hub(hub_arch_map[backbone_name])

    raise ValueError(f"Unsupported backbone '{backbone_name}'")
