"""Public convenience functions."""

from __future__ import annotations

from pathlib import Path

from .pipeline import Path2CellPredictor


def predict(slide: str | Path, out_dir: str | Path = "results", **kwargs):
    return Path2CellPredictor(**kwargs).predict(slide, out_dir=out_dir)


def predict_batch(slides, out_dir: str | Path = "results", **kwargs):
    return Path2CellPredictor(**kwargs).predict_batch(slides, out_dir=out_dir)
