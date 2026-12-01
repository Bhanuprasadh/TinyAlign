"""Tests for TinyLM forward and backward propagation."""

import numpy as np
import pytest

from tinyalign.batching import make_windows
from tinyalign.gradients import check_gradients
from tinyalign.tinylm import (
    ModelConfig,
    TinyLM,
    log_softmax,
)
from tinyalign.tokenizer import CharTokenizer


def sample_batch():
    tokens = CharTokenizer().encode("hello world")

    return make_windows(tokens, 8)


def test_parameter_count():
    model = TinyLM()

    assert model.parameter_count() == 25_625


def test_parameter_bytes():
    model = TinyLM()

    assert model.parameter_bytes() == 102_500


def test_forward_shape():
    model = TinyLM()

    x, _ = sample_batch()

    assert model.forward(x).shape == (11, 97)


def test_softmax_normalization():
    logits = np.array([[1000.0, 1001.0, 1002.0]])

    probabilities = np.exp(log_softmax(logits))

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
    )


def test_uniform_loss():
    model = TinyLM()

    for parameter in model.params.values():
        parameter.fill(0)

    x, y = sample_batch()

    assert model.loss(x, y) == pytest.approx(
        np.log(97),
        abs=1e-6,
    )


def test_gradient_shapes():
    model = TinyLM()

    x, y = sample_batch()

    _, gradients = model.loss_and_gradients(x, y)

    assert set(gradients) == set(model.params)

    for name, parameter in model.params.items():
        assert gradients[name].shape == parameter.shape

        assert np.all(np.isfinite(gradients[name]))


def test_deterministic_initialization():
    first = TinyLM()
    second = TinyLM()

    for name in first.params:
        np.testing.assert_array_equal(
            first.params[name],
            second.params[name],
        )


def test_model_clone():
    original = TinyLM()
    cloned = original.clone()

    cloned.params["E"][0, 0] += 1

    assert not np.array_equal(
        original.params["E"],
        cloned.params["E"],
    )


def test_invalid_context_length():
    model = TinyLM()

    with pytest.raises(ValueError):
        model.forward(np.zeros((2, 7), dtype=np.int64))


def test_invalid_target():
    model = TinyLM()

    x, y = sample_batch()

    y = y.copy()
    y[0] = 97

    with pytest.raises(ValueError):
        model.loss(x, y)


def test_numerical_gradients():
    model = TinyLM(ModelConfig(dtype="float64"))

    x, y = sample_batch()

    report = check_gradients(
        model,
        x,
        y,
        samples_per_parameter=10,
    )

    assert report["passed"], report
