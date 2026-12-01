"""Shared utility functions."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from tinyalign.constants import DEFAULT_SEED


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python and NumPy's legacy random generators."""

    random.seed(seed)
    np.random.seed(seed)


def create_rng(
    seed: int = DEFAULT_SEED,
) -> np.random.Generator:
    """Create an independent NumPy random generator."""

    return np.random.default_rng(seed)


def save_json(
    data: Any,
    path: Path,
) -> None:
    """Save JSON data to a file."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )


def load_json(path: Path) -> Any:
    """Load JSON data from a file."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(65_536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()
