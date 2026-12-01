"""Generate the dataset distribution figure."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from tinyalign.paths import (  # noqa: E402
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
)
from tinyalign.utils import load_json  # noqa: E402


def main() -> None:
    """Plot character-level dataset split sizes."""

    metadata = load_json(PROCESSED_DATA_DIR / "dataset_metadata.json")

    shakespeare = metadata["shakespeare"]
    alpaca = metadata["alpaca"]

    labels = [
        "Shakespeare Train",
        "Shakespeare Held-out",
        "Alpaca Train",
        "Alpaca Validation",
        "Alpaca Test",
    ]

    sizes = [
        shakespeare["train_characters"],
        shakespeare["heldout_characters"],
        alpaca["train_characters"],
        alpaca["validation_characters"],
        alpaca["test_characters"],
    ]

    colors = [
        "#2563eb",
        "#93c5fd",
        "#16a34a",
        "#d97706",
        "#86efac",
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        labels,
        sizes,
        color=colors,
    )

    ax.invert_yaxis()

    ax.bar_label(
        bars,
        labels=[f"{size:,}" for size in sizes],
        padding=5,
    )

    ax.set_xlim(0, max(sizes) * 1.2)

    ax.set_title(
        "TinyAlign — Character-Level Dataset Distribution",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("Number of characters")

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = FIGURES_DIR / "task01_dataset_distribution.png"

    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Figure saved to: {destination}")


if __name__ == "__main__":
    main()
