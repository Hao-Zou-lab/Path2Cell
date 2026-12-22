"""单张和批量切片使用同一个预测入口。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

import pandas as pd
import torch
from filelock import FileLock

from .config import Path2CellConfig, load_config
from .features import open_slide, slide_features
from .models import infer_target, load_encoder, load_target, resolve_device, sha256
from .results import SlidePrediction, summary_columns, write_csv, write_json

SLIDE_SUFFIXES = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs"}


def _slide_paths(value: str | Path | Iterable[str | Path]) -> list[Path]:
    items = [value] if isinstance(value, (str, Path)) else value
    slides = []
    for item in items:
        path = Path(item).expanduser().resolve()
        if path.is_dir():
            slides.extend(
                sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SLIDE_SUFFIXES)
            )
        else:
            slides.append(path)
    if not slides:
        raise ValueError("没有找到可处理的切片")
    return slides


class Path2CellPredictor:
    """共享编码器与两个独立的二分类模型，按配置顺序输出结果。"""

    def __init__(
        self,
        config: Path2CellConfig | None = None,
        config_path: str | Path | None = None,
        *,
        model_dir: str | Path | None = None,
        device: str | torch.device = "auto",
        save_heatmaps: bool = True,
        save_colocation: bool = True,
        progress: Callable[[str], None] | None = None,
    ):
        if config is not None and (config_path or model_dir):
            raise ValueError("已传入配置对象，请直接在该对象中指定权重")
        self.config = config or load_config(config_path, model_dir=model_dir)
        self.device = resolve_device(device)
        self.save_heatmaps = save_heatmaps
        self.save_colocation = save_colocation
        self.progress = progress

    @classmethod
    def from_config(cls, path: str | Path, **kwargs):
        return cls(config_path=path, **kwargs)

    @cached_property
    def _models(self):
        missing = [t.name for t in self.config.targets if not t.checkpoint.is_file()]
        if missing:
            raise FileNotFoundError(
                f"缺少亚群模型 {', '.join(missing)}。请先调用 Path2Cell.train() 训练，"
                "或将 model_dir 指向已训练的模型目录。"
            )
        if self.progress:
            self.progress(f"在 {self.device} 上加载模型")
        encoder, transform = load_encoder(self.config.encoder, self.device)
        targets = [load_target(t, self.config.model, self.device) for t in self.config.targets]
        hashes = {
            "encoder": sha256(self.config.encoder.checkpoint),
            "targets": {t.output_tag: sha256(t.checkpoint) for t in self.config.targets},
        }
        return encoder, transform, targets, hashes

    def _predict_slide(self, path: Path, output: Path) -> SlidePrediction:
        if not path.is_file():
            raise FileNotFoundError(path)
        if self.progress:
            self.progress(f"处理 {path.name}")
        config = self.config
        cache = output / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        encoder, transform, targets, hashes = self._models
        slide = open_slide(path, config.segmentation, cache)
        with FileLock(cache / "prediction.lock"), slide as (wsi, signature):
            coords, features = slide_features(
                wsi,
                signature,
                cache / f"{path.stem}_features.h5",
                config,
                encoder,
                transform,
                hashes["encoder"],
                self.device,
            )
            features = features.to(self.device)
            outputs = {t.config.output_tag: infer_target(t, features, self.device) for t in targets}
            del features
            p = config.patching
            metadata = {
                "config": asdict(config),
                "device": str(self.device),
                "save_heatmaps": self.save_heatmaps,
                "save_colocation": self.save_colocation,
                "slide_id": path.stem,
                "slide": str(path),
                "sha256": hashes,
                "patch_size_level0": wsi.patch_size_level0(p.level, p.patch_size, p.custom_downsample),
                "mpp_x": wsi.wsi.properties.get("openslide.mpp-x"),
                "mpp_y": wsi.wsi.properties.get("openslide.mpp-y"),
            }
            result = SlidePrediction.from_outputs(path, output, config, coords, outputs, metadata)
            result.write_outputs(wsi, self.save_heatmaps, self.save_colocation)
            return result

    def predict(self, slide: str | Path, out_dir: str | Path = "results") -> SlidePrediction:
        slides = _slide_paths(slide)
        if len(slides) != 1:
            raise ValueError("单张预测仅接受一张切片，多张切片请调用 predict_batch")
        return self._predict_slide(slides[0], Path(out_dir).expanduser().resolve())

    def predict_batch(
        self, slides: str | Path | Iterable[str | Path], out_dir: str | Path = "results"
    ) -> dict:
        paths = _slide_paths(slides)
        output = Path(out_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        results = {}
        failures = []
        seen = set()
        with FileLock(output / "batch.lock"):
            for path in paths:
                slide_id = path.stem
                try:
                    if slide_id.casefold() in seen:
                        raise ValueError(f"同一批次中切片编号 {slide_id!r} 重复，请使用不同文件名")
                    results[slide_id] = self._predict_slide(path, output / slide_id)
                    seen.add(slide_id.casefold())
                except Exception as error:
                    failures.append(
                        {
                            "slide_id": slide_id,
                            "slide": str(path),
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )

            summary = pd.DataFrame(
                [r.summary for r in results.values()], columns=summary_columns(self.config.tags)
            )
            write_csv(output / "batch_summary.csv", summary)
            report = pd.DataFrame(failures, columns=["slide_id", "slide", "error"])
            write_csv(output / "failed_slides.csv", report)
            write_json(
                output / "batch_summary.json",
                {
                    "n_total": len(paths),
                    "n_ok": len(results),
                    "failed": failures,
                },
            )
        return {"summary": summary, "results": results, "failures": failures, "out_dir": output}
