"""Model-independent evaluation metrics."""

import math

import numpy as np


def uniform_baseline_loss(vocab_size: int) -> float:
    """Cross-entropy loss for uniform predictions."""

    if vocab_size <= 0:
        raise ValueError("Vocabulary size must be positive.")

    return math.log(vocab_size)


def perplexity(loss: float) -> float:
    """Convert cross-entropy loss in nats to perplexity."""

    return math.exp(loss)


def bits_per_character(loss: float) -> float:
    """Convert cross-entropy loss to bits per character."""

    return loss / math.log(2)


def forgetting_score(
    base_loss: float,
    adapted_loss: float,
) -> float:
    """Measure degradation on the original domain."""

    return adapted_loss - base_loss


def adaptation_improvement(
    base_loss: float,
    adapted_loss: float,
) -> float:
    """Measure improvement on the target domain."""

    return base_loss - adapted_loss


def compression_ratio(
    original_size: int,
    compressed_size: int,
) -> float:
    """Calculate original-to-compressed size ratio."""

    if original_size <= 0 or compressed_size <= 0:
        raise ValueError("Sizes must be positive.")

    return original_size / compressed_size


def size_reduction_percentage(
    original_size: int,
    compressed_size: int,
) -> float:
    """Calculate percentage reduction in storage size."""

    if original_size <= 0 or compressed_size < 0:
        raise ValueError("Invalid storage size.")

    return (1 - compressed_size / original_size) * 100


def cross_entropy_from_logits(
    logits: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Compute numerically stable mean cross-entropy."""

    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets)

    if logits.ndim != 2:
        raise ValueError("Logits must have shape (samples, vocabulary).")

    if targets.ndim != 1:
        raise ValueError("Targets must be one-dimensional.")

    if logits.shape[0] != targets.shape[0]:
        raise ValueError("Sample counts must match.")

    if logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError("Inputs must not be empty.")

    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Targets must contain integer IDs.")

    if np.any(targets < 0) or np.any(targets >= logits.shape[1]):
        raise ValueError("Target IDs are out of range.")

    if not np.all(np.isfinite(logits)):
        raise ValueError("Logits must be finite.")

    shifted_logits = logits - np.max(
        logits,
        axis=1,
        keepdims=True,
    )

    log_sum_exp = np.log(
        np.sum(
            np.exp(shifted_logits),
            axis=1,
        )
    )

    target_logits = shifted_logits[
        np.arange(targets.size),
        targets,
    ]

    losses = log_sum_exp - target_logits

    return float(np.mean(losses))
