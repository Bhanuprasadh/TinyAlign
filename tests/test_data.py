"""Tests for dataset preparation and splitting."""

import csv
import json

import pytest

from tinyalign.data import (
    format_preference_sequence,
    prepare_alpaca,
    prepare_shakespeare,
    prepare_truthfulqa,
    read_jsonl,
    read_text,
    require_minimum_length,
    write_jsonl,
    write_text,
)


def test_text_roundtrip(tmp_path):
    path = tmp_path / "sample.txt"

    text = "Hello\nWorld!"

    write_text(text, path)

    assert read_text(path) == text


def test_jsonl_roundtrip(tmp_path):
    path = tmp_path / "sample.jsonl"

    records = [
        {"chosen": "correct", "rejected": "wrong"},
        {"chosen": "yes", "rejected": "no"},
    ]

    write_jsonl(records, path)

    assert read_jsonl(path) == records


def test_minimum_length_valid():
    require_minimum_length("abc", 3, "sample")


def test_minimum_length_invalid():
    with pytest.raises(ValueError):
        require_minimum_length("abc", 4, "sample")


def test_preference_sequence_format():
    result = format_preference_sequence(
        "What is 2 + 2?",
        "4",
    )

    assert result == "q: What is 2 + 2?\na: 4\n"


def test_shakespeare_split(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyalign.data.SHAKESPEARE_TRAIN_SIZE", 5)

    monkeypatch.setattr("tinyalign.data.SHAKESPEARE_HELDOUT_SIZE", 3)

    source = tmp_path / "input.txt"
    output = tmp_path / "processed"

    write_text("abcdefghij", source)

    metadata = prepare_shakespeare(source, output)

    assert read_text(output / "shakespeare_train.txt") == "abcde"

    assert read_text(output / "shakespeare_heldout.txt") == "fgh"

    assert metadata["unused_characters"] == 2


def test_alpaca_split(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyalign.data.ALPACA_RECORD_LIMIT", 3)

    monkeypatch.setattr("tinyalign.data.ALPACA_TRAIN_SIZE", 4)

    monkeypatch.setattr("tinyalign.data.ALPACA_VALIDATION_SIZE", 2)

    monkeypatch.setattr("tinyalign.data.ALPACA_TEST_SIZE", 2)

    records = [
        {"output": "abcdefgh"},
        {"output": "Café"},
        {"output": "ijklmnop"},
        {"output": "outside selection"},
    ]

    source = tmp_path / "alpaca.json"
    output = tmp_path / "processed"

    source.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    metadata = prepare_alpaca(source, output)

    assert metadata["selected_records"] == 3
    assert metadata["accepted_records"] == 2
    assert metadata["non_ascii_records"] == 1

    assert read_text(output / "alpaca_train.txt") == "abcd"

    assert read_text(output / "alpaca_validation.txt") == "ef"

    assert read_text(output / "alpaca_test.txt") == "gh"


def test_truthfulqa_split(tmp_path, monkeypatch):
    monkeypatch.setattr("tinyalign.data.TRUTHFULQA_TRAIN_PAIRS", 2)

    source = tmp_path / "TruthfulQA.csv"
    output = tmp_path / "processed"

    rows = [
        ["Question 1", "Correct 1", "Wrong 1"],
        ["Question 2", "Correct 2", "Wrong 2"],
        ["Question 3", "Correct 3", "Wrong 3"],
        ["Question 4", "", "Wrong 4"],
        ["Question 5", "Same", "Same"],
    ]

    with source.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "Question",
                "Best Answer",
                "Best Incorrect Answer",
            ]
        )

        writer.writerows(rows)

    metadata = prepare_truthfulqa(source, output)

    train = read_jsonl(output / "truthfulqa_train.jsonl")

    test = read_jsonl(output / "truthfulqa_test.jsonl")

    assert metadata["valid_pairs"] == 3
    assert metadata["invalid_rows"] == 1
    assert metadata["identical_pairs"] == 1

    assert len(train) == 2
    assert len(test) == 1

    assert train[0]["chosen"] == ("q: Question 1\na: Correct 1\n")

    assert test[0]["question"] == "Question 3"

    assert metadata["question_overlap_count"] == 0


def test_truthfulqa_missing_columns(tmp_path):
    source = tmp_path / "invalid.csv"

    source.write_text(
        "Question,Answer\nQ,A\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing columns"):
        prepare_truthfulqa(
            source,
            tmp_path / "processed",
        )
