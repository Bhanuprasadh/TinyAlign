"""Tests for character-level tokenisation."""

import numpy as np
import pytest

from tinyalign.tokenizer import (
    PAD_ID,
    UNKNOWN_ID,
    VOCABULARY,
    CharTokenizer,
)


def test_vocabulary_size():
    assert len(VOCABULARY) == 97


def test_unique_vocabulary():
    assert len(set(VOCABULARY)) == 97


def test_known_token_ids():
    tokenizer = CharTokenizer()

    assert tokenizer.encode("A?a").tolist() == [35, 33, 67]


def test_roundtrip():
    tokenizer = CharTokenizer()

    text = "Hello, world!\n"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_unknown_character():
    tokenizer = CharTokenizer()

    assert tokenizer.encode("é")[0] == UNKNOWN_ID


def test_context_padding():
    tokenizer = CharTokenizer()

    context = tokenizer.encode_context("AB", 4)

    assert context.tolist() == [PAD_ID, PAD_ID, 35, 36]


def test_context_truncation():
    tokenizer = CharTokenizer()

    context = tokenizer.encode_context("ABCDE", 3)

    assert context.tolist() == [37, 38, 39]


def test_empty_context():
    tokenizer = CharTokenizer()

    context = tokenizer.encode_context("", 8)

    assert np.all(context == PAD_ID)


def test_invalid_token():
    with pytest.raises(ValueError):
        CharTokenizer().decode([97])


def test_all_supported_characters():
    tokenizer = CharTokenizer()

    text = "\n" + "".join(chr(code) for code in range(32, 127))

    assert tokenizer.decode(tokenizer.encode(text)) == text
