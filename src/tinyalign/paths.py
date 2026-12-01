"""Centralised filesystem paths for TinyAlign."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Configuration
CONFIG_DIR = PROJECT_ROOT / "configs"

# Dataset directories
DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Raw datasets
SHAKESPEARE_FILE = RAW_DATA_DIR / "input.txt"
ALPACA_FILE = RAW_DATA_DIR / "alpaca_data.json"
TRUTHFULQA_FILE = RAW_DATA_DIR / "TruthfulQA.csv"

# Experiment artifacts
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"
LOG_DIR = ARTIFACTS_DIR / "logs"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
TABLES_DIR = ARTIFACTS_DIR / "tables"

# Documentation
REPORT_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""

    directories = (
        CONFIG_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        CHECKPOINT_DIR,
        LOG_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        REPORT_DIR,
        DOCS_DIR,
    )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
