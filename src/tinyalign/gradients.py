"""Numerical verification of analytical gradients."""

import numpy as np

from tinyalign.tinylm import TinyLM


def check_gradients(
    model: TinyLM,
    contexts: np.ndarray,
    targets: np.ndarray,
    samples_per_parameter: int = 20,
    epsilon: float = 1e-5,
    atol: float = 1e-7,
    rtol: float = 1e-4,
    seed: int = 42,
) -> dict:
    """Compare analytical and central-difference gradients."""

    if model.dtype != np.dtype("float64"):
        raise ValueError("Gradient checking requires float64 parameters.")

    if samples_per_parameter <= 0 or epsilon <= 0:
        raise ValueError("Invalid gradient checking settings.")

    rng = np.random.default_rng(seed)

    loss, analytical = model.loss_and_gradients(
        contexts,
        targets,
    )

    report = {
        "loss": loss,
        "parameters": {},
        "passed": True,
    }

    for name, parameter in model.params.items():
        count = min(
            samples_per_parameter,
            parameter.size,
        )

        flat_indices = rng.choice(
            parameter.size,
            size=count,
            replace=False,
        )

        if name == "E":
            active_rows = np.unique(contexts)

            active_indices = (
                active_rows[:, None] * parameter.shape[1]
                + np.arange(parameter.shape[1])
            ).ravel()

            active_count = min(count, len(active_indices))

            flat_indices = np.unique(
                np.concatenate(
                    [
                        flat_indices,
                        rng.choice(
                            active_indices,
                            size=active_count,
                            replace=False,
                        ),
                    ]
                )
            )

        absolute_errors = []
        relative_errors = []

        passed = True

        for flat_index in flat_indices:
            index = np.unravel_index(
                flat_index,
                parameter.shape,
            )

            original = parameter[index].item()

            try:
                parameter[index] = original + epsilon

                loss_plus = model.loss(contexts, targets)

                parameter[index] = original - epsilon

                loss_minus = model.loss(contexts, targets)

            finally:
                parameter[index] = original

            numerical = (loss_plus - loss_minus) / (2.0 * epsilon)

            expected = float(analytical[name][index])

            absolute_error = abs(numerical - expected)

            relative_error = absolute_error / max(
                1e-12,
                abs(numerical) + abs(expected),
            )

            absolute_errors.append(absolute_error)

            relative_errors.append(relative_error)

            if not np.isclose(
                numerical,
                expected,
                atol=atol,
                rtol=rtol,
            ):
                passed = False

        report["parameters"][name] = {
            "checked_elements": len(flat_indices),
            "max_absolute_error": float(max(absolute_errors)),
            "max_relative_error": float(max(relative_errors)),
            "passed": bool(passed),
        }

        report["passed"] &= bool(passed)

    return report
