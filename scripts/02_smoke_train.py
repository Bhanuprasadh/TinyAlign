"""Controlled TinyLM learning experiment."""

import time

import numpy as np

from tinyalign.batching import iter_batches, make_windows
from tinyalign.optimizer import Adam
from tinyalign.paths import METRICS_DIR
from tinyalign.tinylm import TinyLM
from tinyalign.tokenizer import CharTokenizer
from tinyalign.utils import save_json


def main() -> None:
    print("=" * 65)
    print("TINYALIGN — SMOKE TRAINING")
    print("=" * 65)

    tokenizer = CharTokenizer()

    model = TinyLM()

    optimizer = Adam(
        model.params,
        learning_rate=0.005,
    )

    text = "hello world\n" * 100

    tokens = tokenizer.encode(text)

    x, y = make_windows(
        tokens,
        model.config.context_length,
    )

    rng = np.random.default_rng(42)

    initial_loss = model.loss(x, y)

    history = []

    print(f"Training characters : {len(tokens):,}")
    print(f"Model parameters    : {model.parameter_count():,}")
    print(f"Initial loss        : {initial_loss:.6f}")

    print("\n[TRAINING]")

    start = time.perf_counter()

    for epoch in range(1, 21):
        epoch_start = time.perf_counter()

        total_loss = 0.0
        total_examples = 0

        for batch_x, batch_y in iter_batches(
            x,
            y,
            batch_size=64,
            shuffle=True,
            rng=rng,
        ):
            loss, gradients = model.loss_and_gradients(
                batch_x,
                batch_y,
            )

            optimizer.step(gradients)

            total_loss += loss * len(batch_y)

            total_examples += len(batch_y)

        train_loss = total_loss / total_examples

        evaluation_loss = model.loss(x, y)

        elapsed = time.perf_counter() - epoch_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "evaluation_loss": evaluation_loss,
                "seconds": elapsed,
            }
        )

        print(
            f"Epoch {epoch:02d}/20 | "
            f"Train: {train_loss:.6f} | "
            f"Eval: {evaluation_loss:.6f} | "
            f"Time: {elapsed:.3f}s"
        )

    final_loss = model.loss(x, y)

    duration = time.perf_counter() - start

    reduction = (initial_loss - final_loss) / initial_loss * 100

    passed = bool(np.isfinite(final_loss) and final_loss < initial_loss * 0.5)

    report = {
        "training_characters": len(tokens),
        "epochs": 20,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduction_percent": reduction,
        "duration_seconds": duration,
        "passed": passed,
        "history": history,
    }

    save_json(
        report,
        METRICS_DIR / "smoke_training.json",
    )

    print("\n[RESULTS]")

    print(f"Initial loss   : {initial_loss:.6f}")
    print(f"Final loss     : {final_loss:.6f}")
    print(f"Loss reduction : {reduction:.2f}%")
    print(f"Total duration : {duration:.3f}s")

    if not passed:
        raise RuntimeError("Smoke training convergence check failed.")

    print("\nSmoke training: PASSED")

    print("=" * 65)


if __name__ == "__main__":
    main()
