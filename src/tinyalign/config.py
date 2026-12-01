"""Configuration management for TinyAlign."""

import tomllib
from pathlib import Path
from typing import Any

from tinyalign.paths import CONFIG_DIR


def load_config(path: Path) -> dict[str, Any]:
    """Load a TOML configuration file."""

    if not path.is_file():
        raise FileNotFoundError(f"Configuration not found: {path}")

    with path.open("rb") as file:
        return tomllib.load(file)


def load_experiment_config(
    name: str,
) -> dict[str, Any]:
    """Load a named experiment configuration."""

    return load_config(CONFIG_DIR / f"{name}.toml")


def get_config_value(
    config: dict[str, Any],
    key: str,
) -> Any:
    """Retrieve a nested configuration value."""

    current: Any = config

    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"Configuration key not found: {key}")

        current = current[part]

    return current
