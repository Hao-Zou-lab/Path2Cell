"""从本地加载共享的图像编码器和独立的亚型预测模型。"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ._vendor.models.model_clam import CLAM_MB, CLAM_SB
from .config import EncoderConfig, ModelConfig, TargetConfig


@dataclass
class LoadedTarget:
    config: TargetConfig
    model: nn.Module


def resolve_device(device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_weights(path: Path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


class _ResNet50(nn.Module):
    """取 ResNet50 第三个残差阶段的输出，每个图块得到 1024 维特征。"""

    def __init__(self, checkpoint: Path):
        super().__init__()
        import timm

        self.model = timm.create_model(
            "resnet50", pretrained=False, features_only=True, out_indices=(3,)
        )
        # 完整的 ImageNet 权重还包含截断点之后的第四阶段和分类头。
        state = {
            key: value
            for key, value in _load_weights(checkpoint).items()
            if not key.startswith(("layer4.", "fc."))
        }
        self.model.load_state_dict(state, strict=True)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, images):
        features = self.model(images)[0]
        return self.pool(features).flatten(1)


def load_encoder(config: EncoderConfig, device: torch.device):
    from torchvision import transforms

    if config.name != "resnet50_trunc":
        raise ValueError(f"不支持的编码器 {config.name!r}")
    if not config.checkpoint.is_file():
        raise FileNotFoundError(f"缺少编码器权重 {config.checkpoint}")
    encoder = _ResNet50(config.checkpoint)
    preprocess = transforms.Compose(
        [
            transforms.Resize(config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return encoder.to(device).eval(), preprocess


def build_target(model_config: ModelConfig):
    model_class = {"clam_sb": CLAM_SB, "clam_mb": CLAM_MB}[model_config.model_type]
    return model_class(
        size_arg=model_config.model_size,
        dropout=model_config.dropout,
        n_classes=model_config.n_classes,
        embed_dim=model_config.embed_dim,
    )


def load_target(config: TargetConfig, model_config: ModelConfig, device: torch.device) -> LoadedTarget:
    model = build_target(model_config)
    # 兼容训练时使用 DataParallel 包裹整网或单个子模块的权重。
    state = {
        key.removeprefix("module.").replace(".module.", "."): value
        for key, value in _load_weights(config.checkpoint).items()
        if "instance_loss_fn" not in key
    }
    model.load_state_dict(state, strict=True)
    return LoadedTarget(config, model.to(device).eval())


@torch.inference_mode()
def infer_target(
    target: LoadedTarget, features: torch.Tensor, device: torch.device
) -> tuple[int, float, np.ndarray]:
    """返回预测类别、整片正类概率和每个图块的原始注意力。"""
    logits, attention = target.model(features.to(device))
    positive = target.config.positive_class
    predicted = logits.argmax(dim=1).item()
    probability = logits.softmax(dim=1)[0, positive].item()
    # 多分支固定取正类注意力，使不同切片的共定位始终指向同一目标。
    branch = positive if isinstance(target.model, CLAM_MB) else 0
    return predicted, probability, attention[branch].cpu().numpy()
