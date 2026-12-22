"""从公开入口覆盖两种正类编号、缓存、批处理与坐标表。"""

from dataclasses import replace
import json
import os

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import yaml

import Path2Cell as p2c
from Path2Cell import features, pipeline
from Path2Cell.models import CLAM_MB, LoadedTarget, infer_target
from Path2Cell.visualization import _class_map


@pytest.fixture
def tiny_case(tmp_path, monkeypatch):
    slide = tmp_path / "小切片.tif"
    Image.new("RGB", (512, 512), (180, 100, 150)).save(slide)
    config_file = tmp_path / "pair.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "targets": [
                    {"name": "First", "tag": "A", "checkpoint": "a.pt", "positive_class": 0},
                    {"name": "Second", "tag": "B", "checkpoint": "b.pt"},
                ],
                "encoder": {"checkpoint": "image.pt"},
                "segmentation": {"a_t": 0, "a_h": 0},
                "plots": {"max_edge": 512},
            }
        ),
        encoding="utf-8",
    )
    for filename in ("image.pt", "a.pt", "b.pt"):
        (tmp_path / filename).write_bytes(filename.encode())

    # 固定模型输出，检验坐标、指标及结果字段，持续集成无需研究权重。
    calls = []

    def fake_extract(wsi, config, encoder, transform, device):
        calls.append(config.encoder.image_size)
        return np.array([[0, 0], [0, 256], [256, 0], [256, 256]]), torch.zeros(4, 1024)

    def fake_infer(target, vectors, device):
        probability = (0.8, 0.2)[target.config.positive_class]
        return 0, probability, np.array([-2.5, 0.0, 0.1, 2.0], dtype=np.float32)

    monkeypatch.setattr(features, "_extract", fake_extract)
    monkeypatch.setattr(pipeline, "load_encoder", lambda *args: (None, None))
    monkeypatch.setattr(
        pipeline, "load_target", lambda target, *_: LoadedTarget(target, torch.nn.Identity())
    )
    monkeypatch.setattr(pipeline, "infer_target", fake_infer)
    return slide, p2c.load_config(config_file), calls


def test_attention_branch_does_not_switch_with_predicted_class():
    model = CLAM_MB().eval()
    with torch.no_grad():
        model.attention_net[-1].attention_c.weight.zero_()
        model.attention_net[-1].attention_c.bias.copy_(torch.tensor([-1.0, 2.0]))
        for i, layer in enumerate(model.classifiers):
            layer.weight.zero_()
            layer.bias.fill_(i)
    features = torch.zeros((3, 1024))
    for positive, score in [(0, -1.0), (1, 2.0)]:
        config = replace(p2c.load_config().targets[0], positive_class=positive)
        predicted, p, attention = infer_target(
            LoadedTarget(config, model), features, torch.device("cpu")
        )
        assert predicted == 1
        assert (p > 0.5) == bool(positive)
        np.testing.assert_array_equal(attention, [score] * 3)


def test_overlapping_patches_are_order_independent():
    boxes = np.array([[0, 0, 4, 2], [1, 0, 5, 2]])
    groups = np.array([2, 3])
    expected = [[2, 2, 2, 3, 3]] * 2
    np.testing.assert_array_equal(_class_map((2, 5), boxes, groups), expected)
    np.testing.assert_array_equal(_class_map((2, 5), boxes[::-1], groups[::-1]), expected)


def test_custom_pair_and_cache(tiny_case, tmp_path):
    slide, config, calls = tiny_case
    output = tmp_path / "结果"
    result = p2c.predict(slide, output, config=config, device="cpu")
    assert result.summary["A_label"] == "High"
    assert result.summary["B_label"] == "Low"
    assert result.summary["A_p_positive"] == 0.8
    assert result.coordination == pytest.approx(0.4)
    assert result.colocation == 1.0
    assert [c for c in result.scores if "_p_" in c] == ["A_p_positive", "B_p_positive"]
    assert result.summary["B_p_positive"] == 0.2
    pd.testing.assert_frame_equal(pd.read_csv(result.paths["slide_csv"]), result.scores)
    assert len(pd.read_csv(output / "a_coords.csv")) == 1
    assert len(pd.read_csv(output / "colocation_coords.csv")) == result.summary["colocation_count"]
    assert len(list(output.glob("*.png"))) == 4
    assert set(result.metadata["images"]) == {p.name for p in output.glob("*.png")}
    with h5py.File(output / "cache" / "小切片_blockmap_A.h5") as store:
        np.testing.assert_array_equal(store["attention_scores"][:], result.patch_scores.A_score)
        np.testing.assert_array_equal(store["coords"][:], result.coords)
    assert result.plot_heatmap("B", cmap="viridis").is_file()
    assert result.plot_colocation().is_file()
    assert p2c.build_colocation_table(result.patch_scores).iloc[0].colocation == 1
    manifest_path = output / "metadata" / "小切片_run.json"
    assert (
        json.loads(manifest_path.read_text(encoding="utf-8"))["config"]["targets"][0]["positive_class"]
        == 0
    )
    changed = replace(
        config, targets=config.targets[::-1], patching=replace(config.patching, batch_size=1)
    )
    p2c.predict(slide, output, config=changed, save_heatmaps=False, save_colocation=False)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["images"] == []
    assert calls == [224]
    resized = replace(config, encoder=replace(config.encoder, image_size=128))
    p2c.predict(slide, output, config=resized)
    assert calls == [224, 128]


def test_batch_failure_retry_and_duplicate_stems(tiny_case, tmp_path):
    slide, config, _ = tiny_case
    out = tmp_path / "batch"
    predictor = p2c.Path2CellPredictor(config=config, save_colocation=False, save_heatmaps=False)
    batch = predictor.predict_batch([tmp_path / "absent" / slide.name, slide, slide], out)
    assert len(batch["results"]) == 1
    errors = pd.read_csv(out / "failed_slides.csv")["error"].tolist()
    assert len(errors) == 2
    assert "FileNotFoundError" in errors[0] and "重复" in errors[1]
    assert json.loads((out / "batch_summary.json").read_text(encoding="utf-8"))["n_total"] == 3
    retried = predictor.predict_batch(tmp_path, out)
    assert not retried["failures"]
    assert pd.read_csv(out / "failed_slides.csv").empty
    single = retried["results"][slide.stem]
    pd.testing.assert_frame_equal(single.scores, retried["summary"])
    failed = predictor.predict_batch([tmp_path / "absent.svs"], out)
    assert not failed["results"]
    assert pd.read_csv(out / "batch_summary.csv").columns.tolist() == single.scores.columns.tolist()


def test_default_pair_with_class_zero(tiny_case, tmp_path):
    slide, config, _ = tiny_case
    targets = tuple(
        replace(t, name=tag, tag=None) for t, tag in zip(config.targets, p2c.load_config().tags)
    )
    r = p2c.predict(slide, tmp_path / "renamed", config=replace(config, targets=targets))
    assert r.summary["POSTN_p_positive"] == 0.8
    assert r.summary["SPP1_p_positive"] == 0.2
    assert [c for c in r.scores if "_p_" in c] == ["POSTN_p_positive", "SPP1_p_positive"]


def test_real_models_if_available(tmp_path):
    config = p2c.load_config(model_dir=os.getenv("PATH2CELL_TEST_MODELS"))
    if not all(item.checkpoint.is_file() for item in (*config.targets, config.encoder)):
        pytest.skip("本地模型目录中缺少教程权重")
    config = replace(config, segmentation=replace(config.segmentation, a_t=0))
    slide = tmp_path / "demo.tif"
    Image.new("RGB", (512, 512), (180, 105, 140)).save(slide)
    result = p2c.predict(slide, tmp_path / "actual", config=config, device="cpu")
    assert result.coords.shape == (4, 2)
    assert result.patch_scores.shape[0] == 4
    assert 0 <= result.coordination <= 1
    assert len(list(result.output_dir.glob("*.png"))) == 4
