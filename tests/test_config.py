"""Tests for configuration management."""

import pytest

from tinyalign.config import (
    get_config_value,
    load_config,
    load_experiment_config,
)


def test_load_config(tmp_path):
    path = tmp_path / "sample.toml"

    path.write_text(
        "[training]\nepochs = 8\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config["training"]["epochs"] == 8


def test_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.toml")


def test_nested_config_value():
    config = {
        "training": {
            "epochs": 10,
        }
    }

    assert get_config_value(config, "training.epochs") == 10


def test_missing_nested_value():
    config = {"training": {}}

    with pytest.raises(KeyError):
        get_config_value(config, "training.learning_rate")


def test_base_experiment_config():
    config = load_experiment_config("base")

    assert config["training"]["epochs"] == 8


def test_adaptation_experiment_config():
    config = load_experiment_config("adaptation")

    assert config["lora"]["ranks"] == [2, 4, 8, 16]
    assert config["lora"]["learning_rate"] == 0.005
    assert config["full_finetuning"]["learning_rate"] == 0.002


def test_dpo_experiment_config():
    config = load_experiment_config("dpo")

    assert config["training"]["beta"] == 0.5
    assert config["training"]["rank"] == 4
    assert config["training"]["batch_size"] == 8


def test_quantization_experiment_config():
    config = load_experiment_config("quantization")

    assert config["quantization"]["bits"] == [8, 4, 2]
