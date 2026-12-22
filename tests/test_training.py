"""只替换图像编码器，离线验证双目标训练、模型保存和重新预测。"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

import Path2Cell as p2c
from Path2Cell import features, pipeline, training


def test_bilingual_label_templates(tmp_path):
    examples = Path(__file__).parents[1] / "examples"
    (tmp_path / "slides").mkdir()
    for name in pd.read_csv(examples / "labels.csv").slide:
        (tmp_path / name).touch()
    targets = p2c.load_config(p2c.default_config_path()).targets

    def read_template(name):
        path = tmp_path / name
        path.write_bytes((examples / name).read_bytes())
        return training._read_labels(path, targets)

    chinese = read_template("labels.csv")
    english = read_template("labels.en.csv")
    pd.testing.assert_frame_equal(chinese, english)
    assert english.loc[0, ["POSTN", "SPP1"]].tolist() == [1, 0]


@pytest.fixture
def training_case(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    (models / "resnet50_a1_in1k.safetensors").touch()
    config = tmp_path / "pair.yaml"
    config.write_text(
        "targets: [{name: A}, {name: B}]\ntraining: {epochs: 2}\nsegmentation: {a_t: 0, a_h: 0}\n",
        encoding="utf-8",
    )
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "slide,patient_id,split,A,B\n"
        "s1.tif,p1,train,高,低\n"
        "s2.tif,p2,train,低,高\n"
        "s3.tif,p3,val,高,高\n"
        "s4.tif,p4,val,低,低\n",
        encoding="utf-8",
    )
    for name in pd.read_csv(labels).slide:
        Image.new("RGB", (512, 512), (180, 100, 150)).save(tmp_path / name)

    extracted = []

    @torch.inference_mode()
    def fake_extract(wsi, *_):
        extracted.append(wsi.name)
        coords = np.array([[0, 0], [0, 256], [256, 0], [256, 256]])
        generator = torch.Generator().manual_seed(int(wsi.name[-1]))
        return coords, torch.randn(4, 1024, generator=generator)

    monkeypatch.setattr(features, "_extract", fake_extract)
    for module in (training, pipeline):
        monkeypatch.setattr(module, "load_encoder", lambda *args: (None, None))
    return labels, {"model_dir": models, "config_path": config, "device": "cpu"}, extracted


def test_train_pair_and_reload(training_case, tmp_path):
    labels, options, extracted = training_case
    predictor = p2c.train(labels, **options)
    assert isinstance(predictor, p2c.Path2CellPredictor)
    assert sorted(extracted) == ["s1", "s2", "s3", "s4"]

    models = options["model_dir"]
    saved = p2c.load_config(model_dir=models)
    assert saved.source_path == models / "config.yaml"
    assert saved.tags == ("A", "B")
    assert [t.checkpoint for t in saved.targets] == [models / "a.pt", models / "b.pt"]
    result = p2c.predict(tmp_path / "s3.tif", tmp_path / "out", model_dir=models, device="cpu")
    assert len(set(result.metadata["sha256"]["targets"].values())) == 2
    for tag in saved.tags:
        assert 0 <= result.summary[f"{tag}_p_positive"] <= 1


@pytest.mark.parametrize("problem", ["patient_overlap", "single_group"])
def test_reject_invalid_labels_before_extraction(training_case, problem):
    labels, options, extracted = training_case
    table = pd.read_csv(labels)
    if problem == "patient_overlap":
        table.loc[2, "patient_id"] = table.loc[0, "patient_id"]
    else:
        table = table.drop(columns="B").rename(columns={"A": "Group"})
    table.to_csv(labels, index=False)
    with pytest.raises(ValueError):
        p2c.train(labels, **options)
    assert not extracted


def test_existing_checkpoint_is_not_overwritten(training_case):
    labels, options, extracted = training_case
    checkpoint = options["model_dir"] / "b.pt"
    checkpoint.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        p2c.train(labels, **options)
    assert checkpoint.read_bytes() == b"existing"
    assert not (options["model_dir"] / "a.pt").exists()
    assert not extracted


def test_ranking_metric_with_ties():
    labels = np.array([False, True, False, True])
    assert training._auc(labels, [0.1, 0.2, 0.2, 0.8]) == pytest.approx(0.875)


def test_prediction_requires_trained_targets(tmp_path):
    slide = tmp_path / "new.tif"
    slide.touch()
    with pytest.raises(FileNotFoundError, match="train"):
        p2c.predict(slide, tmp_path / "out", model_dir=tmp_path / "untrained")
