"""Pure NumPy Adam optimiser."""

import numpy as np


class Adam:
    """Adam with optional global gradient clipping."""

    def __init__(
        self,
        params: dict[str, np.ndarray],
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        max_grad_norm: float | None = None,
    ):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
            raise ValueError("Invalid Adam decay coefficient.")

        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Epsilon must be positive.")

        if max_grad_norm is not None and (
            not np.isfinite(max_grad_norm) or max_grad_norm <= 0
        ):
            raise ValueError("Invalid gradient clipping threshold.")

        self.params = params
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.max_grad_norm = max_grad_norm

        self.t = 0

        self.m = {name: np.zeros_like(value) for name, value in params.items()}

        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(
        self,
        gradients: dict[str, np.ndarray],
    ) -> float:
        """Apply one optimisation step."""

        if set(gradients) != set(self.params):
            raise ValueError("Gradient names do not match.")

        for name, grad in gradients.items():
            if grad.shape != self.params[name].shape:
                raise ValueError(f"Gradient shape mismatch: {name}")

            if not np.all(np.isfinite(grad)):
                raise FloatingPointError(f"Non-finite gradient: {name}")

        grad_norm = float(
            np.sqrt(
                sum(np.sum(grad.astype(np.float64) ** 2) for grad in gradients.values())
            )
        )

        scale = 1.0

        if self.max_grad_norm is not None and grad_norm > self.max_grad_norm:
            scale = self.max_grad_norm / (grad_norm + 1e-12)

        self.t += 1

        correction1 = 1.0 - self.beta1**self.t
        correction2 = 1.0 - self.beta2**self.t

        for name, parameter in self.params.items():
            grad = gradients[name] * scale

            self.m[name] *= self.beta1

            self.m[name] += (1.0 - self.beta1) * grad

            self.v[name] *= self.beta2

            self.v[name] += (1.0 - self.beta2) * grad**2

            m_hat = self.m[name] / correction1

            v_hat = self.v[name] / correction2

            parameter -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

        return grad_norm
