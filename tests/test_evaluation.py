"""Tests for model-independent evaluation metrics."""

import math

import numpy as np
import pytest

from tinyalign.evaluation import (
    adaptation_improvement,
    bits_per_character,
    compression_ratio,
    cross_entropy_from_logits,
    forgetting_score,
    perplexity,
    size_reduction_percentage,
    uniform_baseline_loss,
)


def test_uniform_baseline_loss():
    result = uniform_baseline_loss(97)

    assert result == pytest.approx(math.log(97))


def test_invalid_vocabulary_size():
    with pytest.raises(ValueError):
        uniform_baseline_loss(0)


def test_perplexity():
    assert perplexity(math.log(97)) == pytest.approx(97)


def test_bits_per_character():
    assert bits_per_character(math.log(2)) == pytest.approx(1)


def test_forgetting_score():
    assert forgetting_score(2.4, 3.1) == pytest.approx(0.7)


def test_adaptation_improvement():
    assert adaptation_improvement(3.8, 2.5) == pytest.approx(1.3)


def test_compression_ratio():
    assert compression_ratio(104_000, 26_000) == 4


def test_size_reduction():
    assert size_reduction_percentage(
        104_000,
        26_000,
    ) == pytest.approx(75)


def test_uniform_cross_entropy():
    logits = np.zeros((10, 97))
    targets = np.arange(10)

    loss = cross_entropy_from_logits(
        logits,
        targets,
    )

    assert loss == pytest.approx(math.log(97))


def test_cross_entropy_numerical_stability():
    logits = np.array(
        [
            [1000.0, 1001.0, 1002.0],
        ]
    )

    targets = np.array([2])

    loss = cross_entropy_from_logits(
        logits,
        targets,
    )

    assert np.isfinite(loss)
    assert loss == pytest.approx(0.4076059644)


def test_cross_entropy_invalid_target():
    logits = np.zeros((1, 3))
    targets = np.array([3])

    with pytest.raises(ValueError):
        cross_entropy_from_logits(logits, targets)


def test_cross_entropy_empty_input():
    logits = np.zeros((0, 97))
    targets = np.array([], dtype=int)

    with pytest.raises(ValueError):
        cross_entropy_from_logits(logits, targets)
