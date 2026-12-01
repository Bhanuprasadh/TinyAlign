"""Tests for the NumPy Adam optimiser."""

import numpy as np
import pytest

from tinyalign.optimizer import Adam


def test_first_adam_update():
    params = {"w": np.array([1.0, -1.0])}

    optimizer = Adam(
        params,
        learning_rate=0.01,
    )

    optimizer.step({"w": np.array([2.0, -2.0])})

    np.testing.assert_allclose(
        params["w"],
        [0.99, -0.99],
        atol=1e-7,
    )


def test_zero_gradient():
    params = {"w": np.array([1.0])}

    optimizer = Adam(params)

    optimizer.step({"w": np.array([0.0])})

    assert params["w"][0] == 1.0


def test_step_counter():
    params = {"w": np.array([1.0])}

    optimizer = Adam(params)

    for _ in range(3):
        optimizer.step({"w": np.array([0.5])})

    assert optimizer.t == 3


def test_nonfinite_gradient():
    params = {"w": np.array([1.0])}

    optimizer = Adam(params)

    with pytest.raises(FloatingPointError):
        optimizer.step({"w": np.array([np.nan])})


def test_quadratic_optimization():
    params = {"w": np.array([5.0])}

    optimizer = Adam(
        params,
        learning_rate=0.1,
    )

    for _ in range(100):
        optimizer.step({"w": 2 * params["w"]})

    assert abs(params["w"][0]) < 0.1
