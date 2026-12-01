"""Character-level text preprocessing utilities."""

PRINTABLE_ASCII = frozenset(chr(code) for code in range(32, 127))

SUPPORTED_CHARACTERS = PRINTABLE_ASCII | {"\n"}

UNKNOWN_CHARACTER = "?"


def is_ascii_only(text: str) -> bool:
    """Return whether every character belongs to ASCII."""

    return text.isascii()


def is_supported_character(character: str) -> bool:
    """Check whether a character belongs to the text vocabulary."""

    return character in SUPPORTED_CHARACTERS


def normalize_text(text: str) -> str:
    """Replace unsupported characters with a question mark."""

    return "".join(
        character if character in SUPPORTED_CHARACTERS else UNKNOWN_CHARACTER
        for character in text
    )


def count_unsupported_characters(text: str) -> int:
    """Count characters outside the supported text vocabulary."""

    return sum(character not in SUPPORTED_CHARACTERS for character in text)
