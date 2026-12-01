"""Deterministic character-level tokenizer."""

import numpy as np

PAD_TOKEN = "<PAD>"
PAD_ID = 0
NEWLINE_ID = 1

VOCABULARY = (
    PAD_TOKEN,
    "\n",
    *(chr(code) for code in range(32, 127)),
)

CHAR_TO_ID = {char: index for index, char in enumerate(VOCABULARY)}

ID_TO_CHAR = dict(enumerate(VOCABULARY))

UNKNOWN_ID = CHAR_TO_ID["?"]
VOCAB_SIZE = len(VOCABULARY)


class CharTokenizer:
    """Fixed 97-symbol character tokenizer."""

    vocab_size = VOCAB_SIZE
    pad_id = PAD_ID
    unknown_id = UNKNOWN_ID

    def encode(self, text: str) -> np.ndarray:
        """Convert text into integer token IDs."""

        return np.fromiter(
            (CHAR_TO_ID.get(char, UNKNOWN_ID) for char in text),
            dtype=np.int64,
            count=len(text),
        )

    def decode(
        self,
        tokens: np.ndarray | list[int],
        skip_padding: bool = True,
    ) -> str:
        """Convert token IDs back into text."""

        characters = []

        for token in tokens:
            if not isinstance(token, (int, np.integer)):
                raise TypeError("Token IDs must be integers.")

            token = int(token)

            if token not in ID_TO_CHAR:
                raise ValueError(f"Invalid token ID: {token}")

            if token == PAD_ID and skip_padding:
                continue

            characters.append(ID_TO_CHAR[token])

        return "".join(characters)

    def encode_context(
        self,
        text: str,
        context_length: int,
    ) -> np.ndarray:
        """Encode, truncate and left-pad a context."""

        if context_length <= 0:
            raise ValueError("Context length must be positive.")

        tokens = self.encode(text)[-context_length:]

        context = np.full(
            context_length,
            PAD_ID,
            dtype=np.int64,
        )

        if tokens.size:
            context[-tokens.size :] = tokens

        return context
