"""Generate the Task 1 dataset summary table."""

import pandas as pd

from tinyalign.paths import (
    PROCESSED_DATA_DIR,
    TABLES_DIR,
)
from tinyalign.utils import load_json


def main() -> None:
    """Export dataset statistics as a CSV table."""

    metadata = load_json(PROCESSED_DATA_DIR / "dataset_metadata.json")

    shakespeare = metadata["shakespeare"]
    alpaca = metadata["alpaca"]
    truthfulqa = metadata["truthfulqa"]

    rows = [
        (
            "Shakespeare",
            "Train",
            shakespeare["train_characters"],
            "characters",
        ),
        (
            "Shakespeare",
            "Held-out",
            shakespeare["heldout_characters"],
            "characters",
        ),
        (
            "Alpaca",
            "Train",
            alpaca["train_characters"],
            "characters",
        ),
        (
            "Alpaca",
            "Validation",
            alpaca["validation_characters"],
            "characters",
        ),
        (
            "Alpaca",
            "Test",
            alpaca["test_characters"],
            "characters",
        ),
        (
            "TruthfulQA",
            "Train",
            truthfulqa["train_pairs"],
            "pairs",
        ),
        (
            "TruthfulQA",
            "Test",
            truthfulqa["test_pairs"],
            "pairs",
        ),
    ]

    dataframe = pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "split",
            "size",
            "unit",
        ],
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = TABLES_DIR / "task01_dataset_summary.csv"

    dataframe.to_csv(
        destination,
        index=False,
    )

    print("\nTASK 1 — DATASET SUMMARY\n")

    print(dataframe.to_string(index=False))

    print(f"\nUniform baseline loss: {metadata['uniform_baseline_loss']:.6f}")

    print(f"\nTable saved to: {destination}")


if __name__ == "__main__":
    main()
