"""Tests for autoregressive training examples."""

import numpy as np
import pytest

from tinyalign.batching import (
    iter_batches,
    make_windows,
)


def test_window_shapes():
    tokens = np.array([2, 3, 4, 5])

    x, y = make_windows(tokens, 3)

    assert x.shape == (4, 3)
    assert y.shape == (4,)


def test_window_alignment():
    tokens = np.array([2, 3, 4, 5])

    x, y = make_windows(tokens, 3)

    expected = np.array(
        [
            [0, 0, 0],
            [0, 0, 2],
            [0, 2, 3],
            [2, 3, 4],
        ]
    )

    np.testing.assert_array_equal(x, expected)

    np.testing.assert_array_equal(y, tokens)


def test_final_batch_retained():
    x, y = make_windows(np.arange(2, 12), 3)

    batches = list(iter_batches(x, y, batch_size=4))

    assert [len(batch[1]) for batch in batches] == [4, 4, 2]


def test_shuffle_preserves_examples():
    tokens = np.arange(2, 12)

    x, y = make_windows(tokens, 3)

    batches = list(
        iter_batches(
            x,
            y,
            batch_size=4,
            shuffle=True,
            rng=np.random.default_rng(42),
        )
    )

    observed = np.concatenate([batch[1] for batch in batches])

    np.testing.assert_array_equal(
        np.sort(observed),
        tokens,
    )


def test_empty_tokens():
    with pytest.raises(ValueError):
        make_windows(np.array([], dtype=np.int64))


def test_padding_target_rejected():
    with pytest.raises(ValueError):
        make_windows(np.array([0, 2, 3]))


def test_invalid_batch_size():
    x, y = make_windows(np.array([2, 3]))

    with pytest.raises(ValueError):
        list(iter_batches(x, y, 0))
