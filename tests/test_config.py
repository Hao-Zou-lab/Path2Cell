from dataclasses import replace
from pathlib import Path

import pytest

from Path2Cell import (
    Path2CellConfig,
    TargetConfig,
    default_config_path,
    load_config,
)


def test_python_targets_use_the_same_encoder_as_yaml():
    pair = (TargetConfig("A", "a.pt"), TargetConfig("B", "b.pt"))
    config = Path2CellConfig(targets=pair)
    assert config.encoder == load_config().encoder
    assert pair[0].checkpoint == Path("models/a.pt").resolve()


def test_default_config_uses_external_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config.tags == ("POSTN", "SPP1")
    assert config.source_path == default_config_path()
    weights = tmp_path / "models"
    assert all(target.checkpoint.parent == weights for target in config.targets)
    assert config.encoder.checkpoint.parent == weights
    assert not weights.exists()


def test_minimal_custom_pair_and_weight_resolution(tmp_path):
    yaml_path = tmp_path / "targets.yaml"
    yaml_path.write_text(
        """
targets:
  - name: Fibroblast_A
    checkpoint: a/best.pt
  - name: Macrophage_B
    checkpoint: b/best.pt
""",
        encoding="utf-8",
    )
    config = load_config(yaml_path)
    assert config.tags == ("Fibroblast_A", "Macrophage_B")
    assert config.targets[0].checkpoint == (tmp_path / "a/best.pt").resolve()
    assert config.encoder.checkpoint.parent == tmp_path
    other = load_config(yaml_path, model_dir=tmp_path / "models")
    assert other.encoder.checkpoint == tmp_path / "models" / config.encoder.checkpoint.name
    assert other.targets[0].checkpoint == tmp_path / "models/a/best.pt"
    assert other.targets[1].checkpoint == tmp_path / "models/b/best.pt"


@pytest.mark.parametrize(
    "tags", [("A", "a"), ("A B", "A_B"), ("colocation", "B"), ("A", "patch_scores")]
)
def test_colliding_output_names(tags):
    config = load_config()
    targets = tuple(replace(t, tag=tag) for t, tag in zip(config.targets, tags))
    with pytest.raises(ValueError, match="tag"):
        replace(config, targets=targets)


def test_reject_shared_checkpoint():
    with pytest.raises(ValueError, match="独立"):
        Path2CellConfig(targets=(TargetConfig("A", "same.pt"), TargetConfig("B", "same.pt")))
