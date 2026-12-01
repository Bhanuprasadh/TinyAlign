"""Validate the generated TinyAlign datasets."""

from tinyalign.constants import (
    ALPACA_TEST_SIZE,
    ALPACA_TRAIN_SIZE,
    ALPACA_VALIDATION_SIZE,
    SHAKESPEARE_HELDOUT_SIZE,
    SHAKESPEARE_TRAIN_SIZE,
    TRUTHFULQA_TRAIN_PAIRS,
)
from tinyalign.data import read_jsonl, read_text
from tinyalign.paths import PROCESSED_DATA_DIR
from tinyalign.text import count_unsupported_characters
from tinyalign.utils import load_json, sha256_file


def require(condition: bool, message: str) -> None:
    """Raise an error when a validation check fails."""

    if not condition:
        raise ValueError(message)


def main() -> None:
    """Validate split lengths, vocabulary and integrity."""

    print("=" * 65)
    print("TINYALIGN DATASET INTEGRITY VERIFICATION")
    print("=" * 65)

    expected_lengths = {
        "shakespeare_train.txt": SHAKESPEARE_TRAIN_SIZE,
        "shakespeare_heldout.txt": SHAKESPEARE_HELDOUT_SIZE,
        "alpaca_train.txt": ALPACA_TRAIN_SIZE,
        "alpaca_validation.txt": ALPACA_VALIDATION_SIZE,
        "alpaca_test.txt": ALPACA_TEST_SIZE,
    }

    for filename, expected in expected_lengths.items():
        path = PROCESSED_DATA_DIR / filename

        text = read_text(path)

        require(
            len(text) == expected,
            f"Incorrect split length: {filename}",
        )

        require(
            count_unsupported_characters(text) == 0,
            f"Unsupported characters: {filename}",
        )

        print(f"[PASS] {filename}: {len(text):,} characters")

    train = read_jsonl(PROCESSED_DATA_DIR / "truthfulqa_train.jsonl")

    test = read_jsonl(PROCESSED_DATA_DIR / "truthfulqa_test.jsonl")

    require(
        len(train) == TRUTHFULQA_TRAIN_PAIRS,
        "Incorrect TruthfulQA training size.",
    )

    require(
        len(test) > 0,
        "TruthfulQA test dataset is empty.",
    )

    train_rows = {pair["source_row"] for pair in train}

    test_rows = {pair["source_row"] for pair in test}

    require(
        len(train_rows) == len(train),
        "Duplicate training row identifiers.",
    )

    require(
        len(test_rows) == len(test),
        "Duplicate test row identifiers.",
    )

    require(
        not train_rows.intersection(test_rows),
        "TruthfulQA train/test row overlap detected.",
    )

    require(
        max(train_rows) < min(test_rows),
        "TruthfulQA split order is incorrect.",
    )

    for pair in train + test:
        question = pair["question"]

        chosen = pair["chosen"]
        rejected = pair["rejected"]

        require(
            chosen != rejected,
            "Identical preference sequences.",
        )

        prefix = f"q: {question}\na: "

        require(
            chosen.startswith(prefix),
            "Invalid chosen sequence format.",
        )

        require(
            rejected.startswith(prefix),
            "Invalid rejected sequence format.",
        )

        require(
            chosen.endswith("\n") and rejected.endswith("\n"),
            "Preference sequence missing final newline.",
        )

        require(
            count_unsupported_characters(chosen) == 0
            and count_unsupported_characters(rejected) == 0,
            "Unsupported preference characters.",
        )

    print(f"[PASS] TruthfulQA train: {len(train)} pairs")
    print(f"[PASS] TruthfulQA test: {len(test)} pairs")
    print("[PASS] No train/test source-row overlap")

    train_questions = {pair["question"] for pair in train}

    test_questions = {pair["question"] for pair in test}

    question_overlap = train_questions & test_questions

    if question_overlap:
        print(f"[WARNING] Duplicate questions across splits: {len(question_overlap)}")
    else:
        print("[PASS] No exact question overlap")

    metadata = load_json(PROCESSED_DATA_DIR / "dataset_metadata.json")

    for filename, info in metadata["processed_files"].items():
        path = PROCESSED_DATA_DIR / filename

        require(
            sha256_file(path) == info["sha256"],
            f"File hash mismatch: {filename}",
        )

    print("[PASS] All processed file hashes match")

    print("\nDataset integrity verification: PASSED")

    print("=" * 65)


if __name__ == "__main__":
    main()
