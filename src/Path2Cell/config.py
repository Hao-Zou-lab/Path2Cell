"""从 YAML 读取一对目标及其共享的切片处理参数。"""

from dataclasses import InitVar, asdict, dataclass, field
from pathlib import Path

import yaml


def default_config_path() -> Path:
    return Path(__file__).parent / "configs" / "default.yaml"


ENCODER_FILENAME = "resnet50_a1_in1k.safetensors"


@dataclass(frozen=True)
class TargetConfig:
    name: str
    checkpoint: Path | None = None
    tag: str | None = None
    positive_class: int = 1
    positive_label: str = "High"
    negative_label: str = "Low"
    model_dir: InitVar[Path] = Path("models")

    def __post_init__(self, model_dir):
        file = Path(self.checkpoint or f"{self.output_prefix}.pt").expanduser()
        object.__setattr__(self, "checkpoint", (Path(model_dir) / file).resolve())

    @property
    def output_tag(self) -> str:
        value = self.name if self.tag is None else self.tag
        return "".join(ch if ch.isalnum() else "_" for ch in value).strip("_")

    @property
    def output_prefix(self) -> str:
        return self.output_tag.lower()


@dataclass(frozen=True)
class EncoderConfig:
    name: str = "resnet50_trunc"
    checkpoint: Path = Path("models") / ENCODER_FILENAME
    image_size: int = 224
    feature_dim: int = 1024

    def __post_init__(self):
        object.__setattr__(self, "checkpoint", Path(self.checkpoint).expanduser().resolve())


@dataclass(frozen=True)
class ModelConfig:
    model_type: str = "clam_sb"
    model_size: str = "small"
    dropout: float = 0.25
    n_classes: int = 2
    embed_dim: int = 1024


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 200
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    seed: int = 1
    bag_weight: float = 0.7
    k_sample: int = 8


@dataclass(frozen=True)
class PatchingConfig:
    patch_size: int = 256
    step_size: int = 256
    level: int = 0
    custom_downsample: float = 1.0
    contour_fn: str = "four_pt_easy"
    use_center_shift: bool = False
    batch_size: int = 64


@dataclass(frozen=True)
class SegmentationConfig:
    seg_level: int = -1
    sthresh: int = 8
    mthresh: int = 7
    close: int = 4
    use_otsu: bool = False
    keep_ids: tuple[int, ...] = ()
    exclude_ids: tuple[int, ...] = ()
    a_t: int = 100
    a_h: int = 16
    max_n_holes: int = 8

    def parameters(self) -> dict:
        params = asdict(self)
        params["filter_params"] = {k: params.pop(k) for k in ("a_t", "a_h", "max_n_holes")}
        return params


@dataclass(frozen=True)
class MetricsConfig:
    colocation_quantile: float = 0.75
    strict_greater: bool = True


@dataclass(frozen=True)
class PlotConfig:
    cmap: str = "jet"
    alpha: float = 0.6
    max_edge: int = 4096


@dataclass(frozen=True)
class Path2CellConfig:
    targets: tuple[TargetConfig, TargetConfig]
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    patching: PatchingConfig = field(default_factory=PatchingConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    plots: PlotConfig = field(default_factory=PlotConfig)
    source_path: Path | None = None

    def __post_init__(self):
        prefixes = {target.output_prefix for target in self.targets}
        if len(self.targets) != 2 or len(prefixes) != 2 or "" in prefixes:
            raise ValueError("请配置两个有效的目标，输出标识 tag 忽略大小写后须互异")
        if prefixes & {"colocation", "patch_scores"}:
            raise ValueError("tag 与公共坐标表文件名冲突，请更换标识")
        if self.targets[0].checkpoint == self.targets[1].checkpoint:
            raise ValueError("两个亚群需要各自独立的模型文件")
        train = self.training
        if train.epochs < 1 or not 0 < train.bag_weight <= 1 or train.k_sample < 1:
            raise ValueError("epochs、k_sample 须为正整数，bag_weight 须在 (0, 1] 内")
        if self.model.n_classes != 2 or any(
            type(t.positive_class) is not int or t.positive_class not in (0, 1) for t in self.targets
        ):
            raise ValueError("每个模型须为二分类，positive_class 可设为整数 0 或 1")
        if self.model.model_type not in ("clam_sb", "clam_mb") or self.model.model_size not in (
            "small",
            "big",
        ):
            raise ValueError("模型支持 clam_sb 或 clam_mb，大小支持 small 或 big")
        if (
            self.encoder.name != "resnet50_trunc"
            or self.encoder.feature_dim != 1024
            or self.model.embed_dim != 1024
        ):
            raise ValueError("当前编码器 resnet50_trunc 和 CLAM 输入均须为 1024 维")
        p = self.patching
        if (
            min(p.batch_size, p.patch_size, p.step_size, self.encoder.image_size) < 1
            or p.custom_downsample < 1
        ):
            raise ValueError("图块大小、步长、缩放倍数、编码器输入尺寸及批大小均须至少为 1")
        if not 0 <= self.metrics.colocation_quantile <= 1:
            raise ValueError("colocation_quantile 须在 0 到 1 之间")
        if not all(
            isinstance(v, bool)
            for v in (self.metrics.strict_greater, self.segmentation.use_otsu, p.use_center_shift)
        ):
            raise ValueError("布尔参数请使用 YAML 的 true 或 false，去掉引号")
        if not 0 <= self.plots.alpha <= 1 or self.plots.max_edge < 1:
            raise ValueError("绘图透明度须在 0 到 1 之间，最长边须为正数")

    @property
    def tags(self) -> tuple[str, str]:
        first, second = self.targets
        return first.output_tag, second.output_tag


def load_config(
    path: str | Path | None = None, *, model_dir: str | Path | None = None
) -> Path2CellConfig:
    """优先读取指定配置，否则读取模型目录中的训练配置或使用教程参数。"""
    default = default_config_path()
    directory = Path(model_dir or "models").expanduser().resolve()
    saved = directory / "config.yaml"
    source = Path(path).expanduser().resolve() if path else (saved if saved.is_file() else default)
    if source != default and model_dir is None:
        directory = source.parent
    defaults = yaml.safe_load(default.read_text(encoding="utf-8"))
    data = defaults.copy() if source == default else yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("targets"), list):
        raise ValueError("请在 YAML 的 targets 列表中指定两个目标")

    def section(name):
        return {**defaults[name], **data.pop(name, {})}

    targets = []
    for item in data.pop("targets"):
        if not item.get("name"):
            raise ValueError("每个目标须包含 name")
        targets.append(TargetConfig(**item, model_dir=directory))

    encoder = section("encoder")
    encoder["checkpoint"] = directory / Path(encoder["checkpoint"]).expanduser()

    patching = data.get("patching", {})
    if "patch_size" in patching:
        patching.setdefault("step_size", patching["patch_size"])
    segmentation = section("segmentation")
    for key in ("keep_ids", "exclude_ids"):
        segmentation[key] = tuple(segmentation.get(key, ()))
    config = Path2CellConfig(
        targets=tuple(targets),
        encoder=EncoderConfig(**encoder),
        model=ModelConfig(**section("model")),
        training=TrainingConfig(**section("training")),
        patching=PatchingConfig(**section("patching")),
        segmentation=SegmentationConfig(**segmentation),
        metrics=MetricsConfig(**section("metrics")),
        plots=PlotConfig(**section("plots")),
        source_path=source,
    )
    if data:
        raise ValueError(f"未知配置项 {sorted(data)}")
    return config
