"""Verify TinyLM architecture and analytical gradients."""

import numpy as np

from tinyalign.batching import make_windows
from tinyalign.gradients import check_gradients
from tinyalign.paths import METRICS_DIR
from tinyalign.tinylm import ModelConfig, TinyLM
from tinyalign.tokenizer import CharTokenizer
from tinyalign.utils import save_json


def main() -> None:
    print("=" * 65)
    print("TINYALIGN — MODEL VERIFICATION")
    print("=" * 65)

    model = TinyLM()

    print("\n[MODEL ARCHITECTURE]")

    print(f"Vocabulary      : {model.config.vocab_size}")
    print(f"Context length  : {model.config.context_length}")
    print(f"Embedding dim   : {model.config.embedding_dim}")
    print(f"Hidden dim      : {model.config.hidden_dim}")
    print(f"Precision       : {model.config.dtype}")

    print("\n[PARAMETER ANALYSIS]")

    for name, value in model.params.items():
        print(f"{name:4s} | {str(value.shape):15s} | {value.size:8,d} parameters")

    print(f"\nTotal parameters: {model.parameter_count():,}")

    print(f"Parameter memory: {model.parameter_bytes() / 1024:.2f} KiB")

    if model.parameter_count() != 25_625:
        raise ValueError("Incorrect parameter count.")

    tokenizer = CharTokenizer()

    tokens = tokenizer.encode("hello world\nhello numpy")

    x, y = make_windows(tokens, 8)

    logits = model.forward(x)

    loss, gradients = model.loss_and_gradients(x, y)

    print("\n[FORWARD PROPAGATION]")

    print(f"Context shape : {x.shape}")
    print(f"Target shape  : {y.shape}")
    print(f"Logit shape   : {logits.shape}")
    print(f"Initial loss  : {loss:.8f}")
    print(f"Uniform loss  : {np.log(97):.8f}")

    print("\n[BACKPROPAGATION]")

    for name, gradient in gradients.items():
        print(
            f"{name:4s} | "
            f"shape={str(gradient.shape):15s} | "
            f"norm={np.linalg.norm(gradient):.8f}"
        )

    print("\n[NUMERICAL GRADIENT CHECKING]")

    precise_model = TinyLM(ModelConfig(dtype="float64"))

    report = check_gradients(
        precise_model,
        x,
        y,
        samples_per_parameter=20,
    )

    for name, result in report["parameters"].items():
        status = "PASS" if result["passed"] else "FAIL"

        print(
            f"[{status}] {name:4s} | "
            f"samples={result['checked_elements']:3d} | "
            f"absolute error="
            f"{result['max_absolute_error']:.3e}"
        )

    destination = METRICS_DIR / "model_verification.json"

    save_json(
        {
            "parameter_count": model.parameter_count(),
            "parameter_bytes": model.parameter_bytes(),
            "initial_loss": loss,
            "gradient_check": report,
        },
        destination,
    )

    if not report["passed"]:
        raise RuntimeError("Gradient verification failed.")

    print("\nModel verification: PASSED")

    print(f"Report saved to: {destination}")

    print("=" * 65)


if __name__ == "__main__":
    main()
