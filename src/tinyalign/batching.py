"""Autoregressive context windows and mini-batches."""

from collections.abc import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from tinyalign.tokenizer import PAD_ID, VOCAB_SIZE


def make_windows(
    tokens: np.ndarray,
    context_length: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Create one next-token example per input token."""

    tokens = np.asarray(tokens)

    if context_length <= 0:
        raise ValueError("Context length must be positive.")

    if tokens.ndim != 1:
        raise ValueError("Tokens must be one-dimensional.")

    if not np.issubdtype(tokens.dtype, np.integer):
        raise TypeError("Tokens must contain integers.")

    if tokens.size == 0:
        raise ValueError("Token sequence cannot be empty.")

    if np.any(tokens <= PAD_ID) or np.any(tokens >= VOCAB_SIZE):
        raise ValueError("Invalid token or padding in target sequence.")

    padded = np.pad(
        tokens,
        (context_length, 0),
        constant_values=PAD_ID,
    )

    windows = sliding_window_view(
        padded,
        context_length + 1,
    )

    return windows[:, :-1], windows[:, -1]


def iter_batches(
    contexts: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield mini-batches without dropping final examples."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if contexts.ndim != 2 or targets.ndim != 1:
        raise ValueError("Invalid dataset dimensions.")

    if len(contexts) != len(targets):
        raise ValueError("Context and target counts differ.")

    indices = np.arange(len(targets))

    if shuffle:
        if rng is None:
            raise ValueError("An explicit RNG is required for shuffling.")

        rng.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        selected = indices[start : start + batch_size]

        yield contexts[selected], targets[selected]
