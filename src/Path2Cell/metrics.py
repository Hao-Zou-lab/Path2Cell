"""切片级联合评分与同一批图块的注意力重合度。"""

import math
from collections.abc import Iterable, Iterator

import numpy as np
import pandas as pd


def coordination(probabilities: Iterable[float]) -> float:
    """两个正类概率的几何平均。"""
    first, second = map(float, probabilities)
    if not (0 <= first <= 1 and 0 <= second <= 1):
        raise ValueError("正类概率必须是 0 到 1 之间的有限值")
    return math.sqrt(first * second)


def top_quantile_mask(
    scores: Iterable[float], quantile: float = 0.75, strict_greater: bool = True
) -> np.ndarray:
    values = (
        np.fromiter(scores, float) if isinstance(scores, Iterator) else np.asarray(scores, dtype=float)
    )
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("注意力分数必须是一维非空数组，且所有值均为有限值")
    threshold = np.quantile(values, quantile)
    return values > threshold if strict_greater else values >= threshold


def colocation_masks(
    first_scores: Iterable[float],
    second_scores: Iterable[float],
    quantile: float = 0.75,
    strict_greater: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    first = top_quantile_mask(first_scores, quantile, strict_greater)
    second = top_quantile_mask(second_scores, quantile, strict_greater)
    if first.shape != second.shape:
        raise ValueError("两个目标的注意力必须对应同一批图块")
    return first, second


def summarize_masks(first: np.ndarray, second: np.ndarray) -> dict[str, float | int]:
    """对已经选好的两组图块统计一次，供整片打分、坐标导出和绘图共用。"""
    first_count = int(first.sum())
    second_count = int(second.sum())
    intersection = int(np.count_nonzero(first & second))
    union = first_count + second_count - intersection
    return {
        "first_high_count": first_count,
        "second_high_count": second_count,
        "intersection_count": intersection,
        "union_count": union,
        "colocation": intersection / union if union else math.nan,
    }


def colocation(
    first_scores: Iterable[float],
    second_scores: Iterable[float],
    quantile: float = 0.75,
    strict_greater: bool = True,
) -> dict[str, float | int]:
    masks = colocation_masks(first_scores, second_scores, quantile, strict_greater)
    return summarize_masks(*masks)


def build_colocation_table(
    patch_df: pd.DataFrame,
    *,
    first_score_col: str | None = None,
    second_score_col: str | None = None,
    slide_id_col: str = "slide_id",
    quantile: float = 0.75,
    strict_greater: bool = True,
) -> pd.DataFrame:
    """逐片复算重合度。默认取表中按顺序出现的两列 *_score。"""
    if first_score_col is None and second_score_col is None:
        columns = [col for col in patch_df if isinstance(col, str) and col.endswith("_score")]
        if len(columns) != 2:
            raise ValueError("请显式指定两列注意力分数 first_score_col 和 second_score_col")
        first_score_col, second_score_col = columns
    if not first_score_col or not second_score_col or first_score_col == second_score_col:
        raise ValueError("需要两个不同的注意力列名")
    if patch_df[slide_id_col].isna().any():
        raise ValueError("存在缺少切片编号的图块")
    rows = []
    for slide_id, group in patch_df.groupby(slide_id_col, sort=False, observed=True):
        values = colocation(group[first_score_col], group[second_score_col], quantile, strict_greater)
        rows.append({"slide_id": slide_id, "n_patches": len(group), **values})
    return pd.DataFrame(rows)
