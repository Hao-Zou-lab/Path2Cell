"""从切片级标注训练两套 CLAM 分类器，训练与预测共用同一套特征处理。"""

from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from filelock import FileLock
from scipy.stats import rankdata

from .config import ENCODER_FILENAME, default_config_path, load_config
from .features import atomic_path, open_slide, slide_features
from .models import build_target, load_encoder, resolve_device, sha256
from .pipeline import Path2CellPredictor
from .results import write_csv

_ENCODER_URL = (
    "https://huggingface.co/timm/resnet50.a1_in1k/"
    "resolve/767268603ca0cb0bfe326fa87277f19c419566ef/model.safetensors"
)
_ENCODER_SHA256 = "773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb"


def _read_labels(path, targets):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    names = [target.name for target in targets]
    required = ["slide", "patient_id", "split", *names]
    if len(set(required)) != len(required) or not set(required).issubset(table):
        raise ValueError(f"标注表需要五个不同的列名，分别为 {', '.join(required)}")
    table = table[required].apply(lambda col: col.str.strip())
    if (table == "").any().any() or set(table.split) != {"train", "val"}:
        raise ValueError("请完整填写标注表，split 需包含 train 和 val 两组")
    if (table.groupby("patient_id").split.nunique() > 1).any():
        raise ValueError("同一患者的切片不能同时出现在训练集和验证集")
    table["slide"] = [(path.parent / slide).resolve() for slide in table.slide]
    if table.slide.duplicated().any():
        raise ValueError("每张切片在标注表中只能出现一次")
    for target in targets:
        high = target.positive_class
        labels = (
            table[target.name]
            .str.lower()
            .map({"高": high, "低": 1 - high, "high": high, "low": 1 - high})
        )
        if labels.isna().any():
            raise ValueError(f"{target.name} 列请填写“高”或“低”（High / Low）")
        if (labels.groupby(table.split).nunique() < 2).any():
            raise ValueError(f"{target.name} 在训练集和验证集中都要有高、低两类切片")
        table[target.name] = labels
    for slide in table.slide:
        if not slide.is_file():
            raise FileNotFoundError(slide)
    return table


def _default_encoder(path, progress):
    """不同训练共用下载缓存，每个模型目录可独立使用。"""
    cached = Path(torch.hub.get_dir()) / "checkpoints" / ENCODER_FILENAME
    cached.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cached) + ".lock"):
        if not cached.exists() or sha256(cached) != _ENCODER_SHA256:
            if progress:
                progress("首次使用，正在获取通用 ResNet50 图像编码器")
            torch.hub.download_url_to_file(
                _ENCODER_URL, str(cached), hash_prefix=_ENCODER_SHA256, progress=False
            )
        with atomic_path(path) as temp:
            copyfile(cached, temp)


def _prepare_features(table, config, directory, device, progress):
    path = config.encoder.checkpoint
    if not path.exists() and path == directory / ENCODER_FILENAME:
        _default_encoder(path, progress)
    encoder, transform = load_encoder(config.encoder, device)
    encoder_hash = sha256(path)
    files = []
    for index, slide in enumerate(table.slide):
        if progress:
            progress(f"提取特征 {index + 1}/{len(table)}  {slide.name}")
        cache = directory / "cache" / str(index)
        file = cache / "features.h5"
        with open_slide(slide, config.segmentation, cache) as (wsi, signature):
            slide_features(wsi, signature, file, config, encoder, transform, encoder_hash, device)
        files.append(file)
    return files


def _loss(model, features, label, options):
    """真值对应的分类头区分高、低注意力图块，极小切片避免重复取样。"""
    logits, attention, projected = model(features, return_projected=True)
    y = torch.tensor([label], device=features.device)
    slide_loss = F.cross_entropy(logits, y)
    k = min(options.k_sample, len(features) // 2)
    if k == 0 or options.bag_weight == 1:
        return slide_loss
    branch = label if len(attention) > 1 else 0
    indices = attention[branch].argsort(descending=True, stable=True)
    selected = torch.cat((indices[:k], indices[-k:]))
    predictions = model.instance_classifiers[label](projected[selected])
    classes = (torch.arange(2 * k, device=features.device) < k).long()
    patch_loss = F.cross_entropy(predictions, classes)
    return options.bag_weight * slide_loss + (1 - options.bag_weight) * patch_loss


def _auc(positive, scores):
    """以平均秩处理相同预测值，两个类别都已在读表时检查。"""
    n = positive.sum()
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - n * (n + 1) / 2) / (n * (len(scores) - n)))


def _fit(table, files, config, device, progress):
    options = config.training
    rng = np.random.default_rng(options.seed)
    torch.manual_seed(options.seed)
    models = [build_target(config.model).to(device) for _ in config.targets]
    optimizers = [
        torch.optim.Adam(m.parameters(), lr=options.learning_rate, weight_decay=options.weight_decay)
        for m in models
    ]
    train = table.index[table.split == "train"].to_numpy()
    val = table.index[table.split == "val"].to_numpy()
    labels = table[[t.name for t in config.targets]].to_numpy()
    best_auc, best_state = [-1.0, -1.0], [None, None]
    history = []

    def read_features(index):
        with h5py.File(files[index], "r") as store:
            return torch.from_numpy(store["features"][:]).to(device)

    for epoch in range(1, options.epochs + 1):
        losses = np.zeros(2)
        for model in models:
            model.train()
        for index in rng.permutation(train):
            features = read_features(index)
            for j, (model, optimizer) in enumerate(zip(models, optimizers)):
                optimizer.zero_grad(set_to_none=True)
                loss = _loss(model, features, int(labels[index, j]), options)
                loss.backward()
                optimizer.step()
                losses[j] += loss.item()

        for model in models:
            model.eval()
        scores = np.empty((len(val), 2))
        with torch.no_grad():
            for row, index in enumerate(val):
                features = read_features(index)
                for j, model in enumerate(models):
                    logits, _ = model(features)
                    scores[row, j] = logits.softmax(dim=1)[0, config.targets[j].positive_class].item()
        for j, target in enumerate(config.targets):
            auc = _auc(labels[val, j] == target.positive_class, scores[:, j])
            if not np.isfinite(auc) or not np.isfinite(losses[j]):
                raise ValueError(f"{target.name} 训练出现无效数值，请检查输入特征和学习率")
            if auc > best_auc[j]:
                best_auc[j] = auc
                best_state[j] = {k: v.detach().cpu().clone() for k, v in models[j].state_dict().items()}
            history.append(
                {
                    "epoch": epoch,
                    "target": target.name,
                    "train_loss": losses[j] / len(train),
                    "val_auc": auc,
                }
            )
        if progress:
            progress(
                f"训练 {epoch}/{options.epochs}，最佳验证 AUC  {best_auc[0]:.3f} / {best_auc[1]:.3f}"
            )
    return best_state, pd.DataFrame(history)


def train(
    labels_csv: str | Path,
    model_dir: str | Path = "models",
    *,
    config_path: str | Path | None = None,
    device: str | torch.device = "auto",
    progress=None,
) -> Path2CellPredictor:
    """用两列高低标注训练模型，分别保留验证 AUC 最高的轮次，返回可直接预测的对象。"""
    directory = Path(model_dir).expanduser().resolve()
    config = load_config(config_path or default_config_path(), model_dir=directory)
    table = _read_labels(Path(labels_csv).expanduser().resolve(), config.targets)
    device = resolve_device(device)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / "training.lock"):
        for target in config.targets:
            if not target.checkpoint.is_relative_to(directory) or target.checkpoint.suffix != ".pt":
                raise ValueError("训练生成的分类器须为模型目录内的 .pt 文件")
        for path in (directory / "config.yaml", *(t.checkpoint for t in config.targets)):
            if path.exists():
                raise FileExistsError(f"{path} 已存在，请为新训练指定其他 model_dir")
        files = _prepare_features(table, config, directory, device, progress)
        with torch.random.fork_rng(devices=[] if device.type == "cpu" else None):
            states, history = _fit(table, files, config, device, progress)

        settings = asdict(config)
        settings.pop("source_path")
        for target, state, record in zip(config.targets, states, settings["targets"]):
            with atomic_path(target.checkpoint) as path:
                torch.save(state, path)
            record["checkpoint"] = target.checkpoint.relative_to(directory).as_posix()
        encoder = config.encoder.checkpoint
        settings["encoder"]["checkpoint"] = (
            encoder.relative_to(directory).as_posix()
            if encoder.is_relative_to(directory)
            else str(encoder)
        )
        write_csv(directory / "history.csv", history)
        with atomic_path(directory / "config.yaml") as path:
            path.write_text(
                yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )
    return Path2CellPredictor(model_dir=directory, device=device)
