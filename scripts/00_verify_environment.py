"""Verify the TinyAlign development environment."""

import platform
import sys

import matplotlib
import numpy as np
import pandas as pd

from tinyalign import __version__
from tinyalign.constants import VOCAB_SIZE
from tinyalign.evaluation import (
    bits_per_character,
    cross_entropy_from_logits,
    perplexity,
    uniform_baseline_loss,
)
from tinyalign.paths import PROJECT_ROOT, ensure_directories


def main() -> None:
    """Run environment and mathematical checks."""

    ensure_directories()

    print("=" * 60)
    print("TINYALIGN ENVIRONMENT VERIFICATION")
    print("=" * 60)

    print("\n[PROJECT]")
    print(f"Version       : {__version__}")
    print(f"Project root  : {PROJECT_ROOT}")

    print("\n[SYSTEM]")
    print(f"OS            : {platform.system()}")
    print(f"Architecture  : {platform.machine()}")
    print(f"Python        : {platform.python_version()}")
    print(f"Executable    : {sys.executable}")

    print("\n[DEPENDENCIES]")
    print(f"NumPy         : {np.__version__}")
    print(f"Pandas        : {pd.__version__}")
    print(f"Matplotlib    : {matplotlib.__version__}")

    baseline = uniform_baseline_loss(VOCAB_SIZE)

    logits = np.zeros((10, VOCAB_SIZE))
    targets = np.arange(10)

    computed_loss = cross_entropy_from_logits(
        logits,
        targets,
    )

    print("\n[MATHEMATICAL VERIFICATION]")
    print(f"Vocabulary size       : {VOCAB_SIZE}")
    print(f"Uniform baseline loss : {baseline:.6f}")
    print(f"Computed loss         : {computed_loss:.6f}")
    print(f"Perplexity            : {perplexity(baseline):.6f}")
    print(
        "Bits per character    : "
        f"{bits_per_character(baseline):.6f}"
    )

    if not np.isclose(baseline, computed_loss):
        raise RuntimeError(
            "Cross-entropy verification failed."
        )

    print("\n[STATUS]")
    print("Environment verification: PASSED")
    print("Mathematical verification: PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()