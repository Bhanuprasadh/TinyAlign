"""Tests for character preprocessing."""

from tinyalign.text import (
    SUPPORTED_CHARACTERS,
    count_unsupported_characters,
    is_ascii_only,
    is_supported_character,
    normalize_text,
)


def test_supported_character_count():
    assert len(SUPPORTED_CHARACTERS) == 96


def test_ascii_text():
    assert is_ascii_only("Hello, world!")


def test_non_ascii_text():
    assert not is_ascii_only("Café")


def test_ascii_control_character():
    assert is_ascii_only("\t")


def test_supported_character():
    assert is_supported_character("A")


def test_newline_supported():
    assert is_supported_character("\n")


def test_tab_unsupported():
    assert not is_supported_character("\t")


def test_normalize_unicode():
    assert normalize_text("Café") == "Caf?"


def test_normalize_control_character():
    assert normalize_text("A\tB") == "A?B"


def test_normalize_preserves_newline():
    assert normalize_text("A\nB") == "A\nB"


def test_normalize_preserves_length():
    text = "Hello ₹100 Café"

    assert len(normalize_text(text)) == len(text)


def test_count_unsupported_characters():
    assert count_unsupported_characters("é\t₹") == 3
