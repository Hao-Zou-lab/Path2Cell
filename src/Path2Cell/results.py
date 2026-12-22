"""从同一次推理生成切片表、图块表和空间图。"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Path2CellConfig
from .features import atomic_path, open_slide
from .metrics import colocation_masks, coordination, summarize_masks
from .visualization import save_attention_heatmap, save_colocation_overlay, write_blockmap


def write_json(path: Path, data: dict) -> Path:
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def write_csv(path: Path, data: pd.DataFrame):
    with atomic_path(path) as temp:
        data.to_csv(temp, index=False)


def summary_columns(tags):
    columns = ["slide_id"]
    for tag in tags:
        columns.extend([f"{tag}_label", f"{tag}_p_positive", f"{tag}_high_count"])
    return columns + [
        "Coordination",
        "colocation",
        "colocation_count",
        "colocation_union_count",
        "n_patches",
    ]


@dataclass(repr=False)
class SlidePrediction:
    slide_path: Path
    output_dir: Path
    config: Path2CellConfig
    coords: np.ndarray
    target_predictions: dict[str, tuple[int, float]]
    target_scores: dict[str, np.ndarray]
    masks: tuple[np.ndarray, np.ndarray]
    summary: dict
    metadata: dict

    @classmethod
    def from_outputs(cls, slide_path, output_dir, config, coords, outputs, metadata):
        attention = {tag: values[2] for tag, values in outputs.items()}
        predictions = {tag: values[:2] for tag, values in outputs.items()}
        first, second = config.tags
        masks = colocation_masks(
            attention[first],
            attention[second],
            config.metrics.colocation_quantile,
            config.metrics.strict_greater,
        )
        overlap = summarize_masks(*masks)
        summary = {"slide_id": slide_path.stem}
        for target, count in zip(config.targets, ("first_high_count", "second_high_count")):
            tag = target.output_tag
            predicted, probability = predictions[tag]
            positive = predicted == target.positive_class
            summary[f"{tag}_label"] = target.positive_label if positive else target.negative_label
            summary[f"{tag}_p_positive"] = probability
            summary[f"{tag}_high_count"] = overlap[count]
        summary.update(
            Coordination=coordination([predictions[first][1], predictions[second][1]]),
            colocation=overlap["colocation"],
            colocation_count=overlap["intersection_count"],
            colocation_union_count=overlap["union_count"],
            n_patches=len(coords),
        )
        return cls(
            slide_path, output_dir, config, coords, predictions, attention, masks, summary, metadata
        )

    @property
    def slide_id(self):
        return self.slide_path.stem

    @property
    def scores(self) -> pd.DataFrame:
        return pd.DataFrame([self.summary])

    @property
    def patch_scores(self) -> pd.DataFrame:
        data = {"slide_id": self.slide_id, "x": self.coords[:, 0], "y": self.coords[:, 1]}
        for tag in self.config.tags:
            data[f"{tag}_score"] = self.target_scores[tag].astype(float)
        for tag, high in zip(self.config.tags, self.masks):
            data[f"{tag}_high"] = high
        data["colocation_high"] = self.masks[0] & self.masks[1]
        return pd.DataFrame(data)

    @property
    def coordination(self) -> float:
        return self.summary["Coordination"]

    @property
    def colocation(self) -> float:
        return self.summary["colocation"]

    def __repr__(self):
        return f"SlidePrediction(slide_id={self.slide_id!r}, output_dir={str(self.output_dir)!r})"

    @property
    def paths(self):
        return {
            "slide_csv": self.output_dir / "slide_level_scores.csv",
            "patch_csv": self.output_dir / "patch_scores_coords.csv",
            "colocation_coords_csv": self.output_dir / "colocation_coords.csv",
            "cache_dir": self.output_dir / "cache",
            "meta_dir": self.output_dir / "metadata",
        }

    def write_tables(self):
        paths = self.paths
        patches = self.patch_scores
        keys = ["slide_id", "x", "y"]
        write_csv(paths["patch_csv"], patches)
        write_csv(paths["colocation_coords_csv"], patches.loc[patches["colocation_high"], keys])
        for target, high in zip(self.config.targets, self.masks):
            tag = target.output_tag
            selected = patches.loc[high, [*keys, f"{tag}_score"]]
            write_csv(self.output_dir / f"{target.output_prefix}_coords.csv", selected)
            blockmap = paths["cache_dir"] / f"{self.slide_id}_blockmap_{tag}.h5"
            with atomic_path(blockmap) as temp:
                write_blockmap(temp, self.coords, self.target_scores[tag])
        write_csv(paths["slide_csv"], self.scores)

    def _heatmap(self, wsi, tag, **options):
        plot = self.config.plots
        params = {"cmap": plot.cmap, "alpha": plot.alpha, "max_edge": plot.max_edge}
        params.update(options)
        return save_attention_heatmap(
            self.target_scores[tag],
            self.coords,
            self.output_dir / f"{self.slide_id}_blockmap_{tag}.png",
            wsi_object=wsi,
            patch_size=self.metadata["patch_size_level0"],
            **params,
        )

    def _colocation(self, wsi):
        return save_colocation_overlay(
            self.coords,
            *self.masks,
            self.output_dir / f"{self.slide_id}_colocation_overlay.png",
            wsi_object=wsi,
            value=self.colocation,
            tags=self.config.tags,
            patch_size_level0=self.metadata["patch_size_level0"],
            pure_path=self._pure_path,
            max_edge=self.config.plots.max_edge,
        )

    @property
    def _pure_path(self):
        return self.output_dir / f"{self.slide_id}_colocation_pure.png"

    def plot_heatmap(self, tag: str | None = None, **options) -> Path:
        with open_slide(self.slide_path, self.config.segmentation, self.paths["cache_dir"]) as (wsi, _):
            return self._heatmap(wsi, tag or self.config.tags[0], **options)

    def plot_colocation(self) -> Path:
        with open_slide(self.slide_path, self.config.segmentation, self.paths["cache_dir"]) as (wsi, _):
            return self._colocation(wsi)

    def write_outputs(self, wsi, heatmaps, colocation):
        self.write_tables()
        # 预览失败时保留已成功生成的切片评分，单独提示失败的图片。
        jobs = [(self._heatmap, tag) for tag in self.config.tags] if heatmaps else []
        if colocation:
            jobs.append((self._colocation,))
        images, errors = [], []
        for draw, *args in jobs:
            try:
                images.append(draw(wsi, *args).name)
                if draw == self._colocation:
                    images.append(self._pure_path.name)
            except Exception as error:
                message = f"{self.slide_id} 的 {args[0] if args else '共定位图'} 绘制失败，{error}"
                errors.append(message)
                warnings.warn(message, RuntimeWarning, stacklevel=2)
        self.metadata.update(images=images, plot_errors=errors)
        write_json(self.paths["meta_dir"] / f"{self.slide_id}_run.json", self.metadata)
