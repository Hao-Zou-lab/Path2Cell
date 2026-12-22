import math

import pandas as pd
import pytest

from Path2Cell.metrics import build_colocation_table, colocation, coordination, top_quantile_mask


def test_coordination_and_colocation():
    assert coordination([0.25, 0.64]) == 0.4
    result = colocation([1, 2, 3, 4], [1, 2, 3, 4])
    assert result["intersection_count"] == 1
    assert result["union_count"] == 1
    assert result["colocation"] == 1.0


def test_strict_quantile_and_empty_union():
    assert top_quantile_mask([1, 1, 1, 1]).sum() == 0
    result = colocation([1, 1, 1], [1, 1, 1])
    assert result["union_count"] == 0
    assert math.isnan(result["colocation"])


def test_per_slide_quantiles_and_ties():
    patches = pd.DataFrame(
        {
            "slide_id": ["a"] * 4 + ["b"] * 4,
            "X_score": [1, 2, 3, 3, 100, 110, 120, 130],
            "Y_score": [1, 2, 3, 4, 100, 110, 120, 130],
        }
    )
    assert build_colocation_table(patches).colocation.tolist() == [0, 1]
    assert build_colocation_table(patches, strict_greater=False).colocation.tolist() == [0.5, 1]


def test_invalid_scores_do_not_silently_change_overlap():
    with pytest.raises(ValueError):
        colocation([1, math.nan], [1, 2])
    with pytest.raises(ValueError):
        colocation([1, 2, 3], [1, 2])
