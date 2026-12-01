"""TinyLM: a pure NumPy autoregressive language model."""

from dataclasses import dataclass

import numpy as np

from tinyalign.tokenizer import VOCAB_SIZE


@dataclass(frozen=True)
class ModelConfig:
    """TinyLM architecture configuration."""

    vocab_size: int = VOCAB_SIZE
    context_length: int = 8
    embedding_dim: int = 24
    hidden_dim: int = 80
    seed: int = 42
    dtype: str = "float32"

    def __post_init__(self):
        if self.vocab_size != VOCAB_SIZE:
            raise ValueError("Vocabulary must contain 97 symbols.")

        dimensions = (
            self.context_length,
            self.embedding_dim,
            self.hidden_dim,
        )

        if any(value <= 0 for value in dimensions):
            raise ValueError("Model dimensions must be positive.")

        if self.dtype not in ("float32", "float64"):
            raise ValueError("Unsupported floating-point dtype.")


def xavier_uniform(
    rng: np.random.Generator,
    fan_in: int,
    fan_out: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Xavier uniform weight initialisation."""

    limit = np.sqrt(6.0 / (fan_in + fan_out))

    return rng.uniform(
        -limit,
        limit,
        size=(fan_in, fan_out),
    ).astype(dtype)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable log-softmax."""

    shifted = logits - np.max(
        logits,
        axis=-1,
        keepdims=True,
    )

    return shifted - np.log(
        np.sum(
            np.exp(shifted),
            axis=-1,
            keepdims=True,
        )
    )


class TinyLM:
    """Fixed-context character-level neural language model."""

    def __init__(
        self,
        config: ModelConfig | None = None,
    ):
        self.config = config or ModelConfig()

        cfg = self.config

        rng = np.random.default_rng(cfg.seed)

        self.dtype = np.dtype(cfg.dtype)

        flattened_dim = cfg.context_length * cfg.embedding_dim

        self.params = {
            "E": rng.normal(
                0.0,
                0.02,
                size=(cfg.vocab_size, cfg.embedding_dim),
            ).astype(self.dtype),
            "W1": xavier_uniform(
                rng,
                flattened_dim,
                cfg.hidden_dim,
                self.dtype,
            ),
            "b1": np.zeros(
                cfg.hidden_dim,
                dtype=self.dtype,
            ),
            "W2": xavier_uniform(
                rng,
                cfg.hidden_dim,
                cfg.vocab_size,
                self.dtype,
            ),
            "b2": np.zeros(
                cfg.vocab_size,
                dtype=self.dtype,
            ),
        }

    def parameter_count(self) -> int:
        """Return total model parameter count."""

        return sum(parameter.size for parameter in self.params.values())

    def parameter_bytes(self) -> int:
        """Return parameter storage in bytes."""

        return sum(parameter.nbytes for parameter in self.params.values())

    def _validate_inputs(
        self,
        contexts: np.ndarray,
    ) -> np.ndarray:
        """Validate context token IDs."""

        contexts = np.asarray(contexts)

        if contexts.ndim != 2:
            raise ValueError("Contexts must be two-dimensional.")

        if contexts.shape[1] != self.config.context_length:
            raise ValueError("Incorrect context length.")

        if len(contexts) == 0:
            raise ValueError("Empty context batch.")

        if not np.issubdtype(contexts.dtype, np.integer):
            raise TypeError("Contexts must contain integer IDs.")

        if np.any(contexts < 0) or np.any(contexts >= self.config.vocab_size):
            raise ValueError("Invalid context token ID.")

        return contexts

    def _validate_targets(
        self,
        targets: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """Validate target token IDs."""

        targets = np.asarray(targets)

        if targets.shape != (batch_size,):
            raise ValueError("Incorrect target shape.")

        if not np.issubdtype(targets.dtype, np.integer):
            raise TypeError("Targets must contain integer IDs.")

        if np.any(targets <= 0) or np.any(targets >= self.config.vocab_size):
            raise ValueError("Invalid target token ID.")

        return targets

    def forward(
        self,
        contexts: np.ndarray,
        return_cache: bool = False,
    ):
        """Compute next-character logits."""

        contexts = self._validate_inputs(contexts)

        p = self.params

        embeddings = p["E"][contexts]

        flattened = embeddings.reshape(len(contexts), -1)

        hidden = np.tanh(flattened @ p["W1"] + p["b1"])

        logits = hidden @ p["W2"] + p["b2"]

        if not return_cache:
            return logits

        cache = {
            "contexts": contexts,
            "flattened": flattened,
            "hidden": hidden,
        }

        return logits, cache

    def backward(
        self,
        grad_logits: np.ndarray,
        cache: dict,
    ) -> dict[str, np.ndarray]:
        """Backpropagate an arbitrary logit gradient."""

        p = self.params

        contexts = cache["contexts"]
        flattened = cache["flattened"]
        hidden = cache["hidden"]

        expected_shape = (
            len(contexts),
            self.config.vocab_size,
        )

        if grad_logits.shape != expected_shape:
            raise ValueError("Incorrect logit gradient shape.")

        grad_w2 = hidden.T @ grad_logits

        grad_b2 = grad_logits.sum(axis=0)

        grad_hidden = grad_logits @ p["W2"].T

        grad_z1 = grad_hidden * (1.0 - hidden**2)

        grad_w1 = flattened.T @ grad_z1

        grad_b1 = grad_z1.sum(axis=0)

        grad_flattened = grad_z1 @ p["W1"].T

        grad_embeddings = grad_flattened.reshape(
            len(contexts),
            self.config.context_length,
            self.config.embedding_dim,
        )

        grad_e = np.zeros_like(p["E"])

        np.add.at(
            grad_e,
            contexts,
            grad_embeddings,
        )

        return {
            "E": grad_e,
            "W1": grad_w1,
            "b1": grad_b1,
            "W2": grad_w2,
            "b2": grad_b2,
        }

    def loss(
        self,
        contexts: np.ndarray,
        targets: np.ndarray,
    ) -> float:
        """Compute mean next-character cross-entropy."""

        logits = self.forward(contexts)

        targets = self._validate_targets(
            targets,
            len(logits),
        )

        log_probs = log_softmax(logits)

        indices = np.arange(len(targets))

        return float(-log_probs[indices, targets].mean(dtype=np.float64))

    def loss_and_gradients(
        self,
        contexts: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Compute cross-entropy and analytical gradients."""

        logits, cache = self.forward(
            contexts,
            return_cache=True,
        )

        targets = self._validate_targets(
            targets,
            len(logits),
        )

        log_probs = log_softmax(logits)

        indices = np.arange(len(targets))

        loss = float(-log_probs[indices, targets].mean(dtype=np.float64))

        grad_logits = np.exp(log_probs)

        grad_logits[indices, targets] -= 1.0

        grad_logits /= len(targets)

        gradients = self.backward(
            grad_logits,
            cache,
        )

        return loss, gradients

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return independent copies of model parameters."""

        return {name: value.copy() for name, value in self.params.items()}

    def load_state_dict(
        self,
        state: dict[str, np.ndarray],
    ) -> None:
        """Restore a validated parameter state."""

        if set(state) != set(self.params):
            raise ValueError("Parameter names do not match.")

        for name, value in state.items():
            if value.shape != self.params[name].shape:
                raise ValueError(f"Parameter shape mismatch: {name}")

            if not np.all(np.isfinite(value)):
                raise ValueError(f"Non-finite parameter: {name}")

        for name, value in state.items():
            self.params[name][...] = value

    def clone(self) -> "TinyLM":
        """Create an independent copy of the model."""

        model = TinyLM(self.config)

        model.load_state_dict(self.state_dict())

        return model
