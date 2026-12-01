"""Dataset preparation pipeline for TinyAlign."""

import csv
import json
from pathlib import Path
from typing import Any

from tinyalign.constants import (
    ALPACA_RECORD_LIMIT,
    ALPACA_TEST_SIZE,
    ALPACA_TRAIN_SIZE,
    ALPACA_VALIDATION_SIZE,
    SHAKESPEARE_HELDOUT_SIZE,
    SHAKESPEARE_TRAIN_SIZE,
    TRUTHFULQA_TRAIN_PAIRS,
    UNIFORM_BASELINE_LOSS,
    VOCAB_SIZE,
)
from tinyalign.paths import (
    ALPACA_FILE,
    PROCESSED_DATA_DIR,
    SHAKESPEARE_FILE,
    TRUTHFULQA_FILE,
    ensure_directories,
)
from tinyalign.text import (
    count_unsupported_characters,
    is_ascii_only,
    normalize_text,
)
from tinyalign.utils import save_json, sha256_file


def read_text(path: Path) -> str:
    """Read UTF-8 text without newline conversion."""

    with path.open("r", encoding="utf-8", newline="") as file:
        return file.read()


def write_text(text: str, path: Path) -> None:
    """Save a processed text dataset."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        file.write(text)


def write_jsonl(
    records: list[dict[str, Any]],
    path: Path,
) -> None:
    """Write records in JSON Lines format."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines dataset."""

    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def require_minimum_length(
    text: str,
    required_length: int,
    dataset_name: str,
) -> None:
    """Reject datasets that are too small."""

    if len(text) < required_length:
        raise ValueError(
            f"{dataset_name} requires at least "
            f"{required_length:,} characters, "
            f"but contains only {len(text):,}."
        )


def prepare_shakespeare(
    source: Path = SHAKESPEARE_FILE,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Prepare the Shakespeare training and held-out splits."""

    raw_text = read_text(source)

    train_end = SHAKESPEARE_TRAIN_SIZE

    heldout_end = train_end + SHAKESPEARE_HELDOUT_SIZE

    require_minimum_length(
        raw_text,
        heldout_end,
        "Shakespeare",
    )

    raw_train = raw_text[:train_end]

    raw_heldout = raw_text[train_end:heldout_end]

    train = normalize_text(raw_train)

    heldout = normalize_text(raw_heldout)

    write_text(
        train,
        output_dir / "shakespeare_train.txt",
    )

    write_text(
        heldout,
        output_dir / "shakespeare_heldout.txt",
    )

    return {
        "source": source.name,
        "source_sha256": sha256_file(source),
        "raw_characters": len(raw_text),
        "train_characters": len(train),
        "heldout_characters": len(heldout),
        "unused_characters": (len(raw_text) - heldout_end),
        "train_replacements": (count_unsupported_characters(raw_train)),
        "heldout_replacements": (count_unsupported_characters(raw_heldout)),
    }


def prepare_alpaca(
    source: Path = ALPACA_FILE,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Prepare the Alpaca adaptation datasets."""

    with source.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Alpaca dataset must contain a JSON list.")

    if len(records) < ALPACA_RECORD_LIMIT:
        raise ValueError(f"Alpaca contains fewer than {ALPACA_RECORD_LIMIT} records.")

    selected = records[:ALPACA_RECORD_LIMIT]

    accepted_outputs = []

    non_ascii_count = 0
    invalid_count = 0
    empty_count = 0

    for record in selected:
        if not isinstance(record, dict):
            invalid_count += 1
            continue

        output = record.get("output")

        if not isinstance(output, str):
            invalid_count += 1
            continue

        if not output.strip():
            empty_count += 1
            continue

        if not is_ascii_only(output):
            non_ascii_count += 1
            continue

        accepted_outputs.append(output)

    raw_corpus = "\n".join(accepted_outputs)

    corpus = normalize_text(raw_corpus)

    train_end = ALPACA_TRAIN_SIZE

    validation_end = train_end + ALPACA_VALIDATION_SIZE

    test_end = validation_end + ALPACA_TEST_SIZE

    require_minimum_length(
        corpus,
        test_end,
        "Alpaca",
    )

    train = corpus[:train_end]

    validation = corpus[train_end:validation_end]

    test = corpus[validation_end:test_end]

    write_text(
        train,
        output_dir / "alpaca_train.txt",
    )

    write_text(
        validation,
        output_dir / "alpaca_validation.txt",
    )

    write_text(
        test,
        output_dir / "alpaca_test.txt",
    )

    return {
        "source": source.name,
        "source_sha256": sha256_file(source),
        "raw_records": len(records),
        "selected_records": len(selected),
        "accepted_records": len(accepted_outputs),
        "non_ascii_records": non_ascii_count,
        "invalid_records": invalid_count,
        "empty_records": empty_count,
        "corpus_characters": len(corpus),
        "train_characters": len(train),
        "validation_characters": len(validation),
        "test_characters": len(test),
        "unused_characters": len(corpus) - test_end,
        "unsupported_replacements": (count_unsupported_characters(raw_corpus)),
    }


def format_preference_sequence(
    question: str,
    answer: str,
) -> str:
    """Construct the required DPO sequence format."""

    return f"q: {question}\na: {answer}\n"


def prepare_truthfulqa(
    source: Path = TRUTHFULQA_FILE,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> dict[str, Any]:
    """Prepare TruthfulQA chosen/rejected pairs."""

    required_columns = {
        "Question",
        "Best Answer",
        "Best Incorrect Answer",
    }

    pairs = []

    raw_rows = 0
    invalid_rows = 0
    identical_pairs = 0
    replacements = 0

    with source.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        columns = set(reader.fieldnames or [])

        missing = required_columns - columns

        if missing:
            raise ValueError(f"TruthfulQA missing columns: {missing}")

        for row in reader:
            raw_rows += 1

            question = (row.get("Question") or "").strip()

            chosen = (row.get("Best Answer") or "").strip()

            rejected = (row.get("Best Incorrect Answer") or "").strip()

            if not all((question, chosen, rejected)):
                invalid_rows += 1
                continue

            replacements += sum(
                count_unsupported_characters(text)
                for text in (question, chosen, rejected)
            )

            question = normalize_text(question)
            chosen = normalize_text(chosen)
            rejected = normalize_text(rejected)

            if chosen == rejected:
                identical_pairs += 1
                continue

            pairs.append(
                {
                    "source_row": raw_rows,
                    "question": question,
                    "chosen_answer": chosen,
                    "rejected_answer": rejected,
                    "chosen": format_preference_sequence(question, chosen),
                    "rejected": format_preference_sequence(question, rejected),
                }
            )

    if len(pairs) <= TRUTHFULQA_TRAIN_PAIRS:
        raise ValueError(
            f"TruthfulQA must contain more than {TRUTHFULQA_TRAIN_PAIRS} valid pairs."
        )

    train = pairs[:TRUTHFULQA_TRAIN_PAIRS]

    test = pairs[TRUTHFULQA_TRAIN_PAIRS:]

    write_jsonl(
        train,
        output_dir / "truthfulqa_train.jsonl",
    )

    write_jsonl(
        test,
        output_dir / "truthfulqa_test.jsonl",
    )

    train_questions = {pair["question"] for pair in train}

    test_questions = {pair["question"] for pair in test}

    return {
        "source": source.name,
        "source_sha256": sha256_file(source),
        "raw_rows": raw_rows,
        "invalid_rows": invalid_rows,
        "identical_pairs": identical_pairs,
        "valid_pairs": len(pairs),
        "train_pairs": len(train),
        "test_pairs": len(test),
        "question_overlap_count": len(train_questions & test_questions),
        "unsupported_replacements": replacements,
    }


def prepare_all_datasets() -> dict[str, Any]:
    """Execute the complete dataset preparation pipeline."""

    ensure_directories()

    required_files = (
        SHAKESPEARE_FILE,
        ALPACA_FILE,
        TRUTHFULQA_FILE,
    )

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset not found: {path}")

    metadata = {
        "vocab_size": VOCAB_SIZE,
        "uniform_baseline_loss": (UNIFORM_BASELINE_LOSS),
        "shakespeare": prepare_shakespeare(),
        "alpaca": prepare_alpaca(),
        "truthfulqa": prepare_truthfulqa(),
    }

    processed_files = (
        "shakespeare_train.txt",
        "shakespeare_heldout.txt",
        "alpaca_train.txt",
        "alpaca_validation.txt",
        "alpaca_test.txt",
        "truthfulqa_train.jsonl",
        "truthfulqa_test.jsonl",
    )

    metadata["processed_files"] = {
        filename: {
            "sha256": sha256_file(PROCESSED_DATA_DIR / filename),
            "size_bytes": (PROCESSED_DATA_DIR / filename).stat().st_size,
        }
        for filename in processed_files
    }

    save_json(
        metadata,
        PROCESSED_DATA_DIR / "dataset_metadata.json",
    )

    return metadata
