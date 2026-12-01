"""Task 1: Prepare all datasets and report their statistics."""

from tinyalign.data import prepare_all_datasets
from tinyalign.paths import PROCESSED_DATA_DIR


def main() -> None:
    """Run dataset preparation and print the summary."""

    print("=" * 65)
    print("TINYALIGN — TASK 1: DATASET PREPARATION")
    print("=" * 65)

    metadata = prepare_all_datasets()

    shakespeare = metadata["shakespeare"]
    alpaca = metadata["alpaca"]
    truthfulqa = metadata["truthfulqa"]

    print("\n[SHAKESPEARE]")

    print(f"Raw characters       : {shakespeare['raw_characters']:,}")
    print(f"Training characters  : {shakespeare['train_characters']:,}")
    print(f"Held-out characters  : {shakespeare['heldout_characters']:,}")
    print(f"Unused characters    : {shakespeare['unused_characters']:,}")

    print("\n[ALPACA]")

    print(f"Raw records          : {alpaca['raw_records']:,}")
    print(f"Selected records     : {alpaca['selected_records']:,}")
    print(f"Accepted records     : {alpaca['accepted_records']:,}")
    print(f"Non-ASCII records    : {alpaca['non_ascii_records']:,}")
    print(f"Invalid records      : {alpaca['invalid_records']:,}")
    print(f"Empty records        : {alpaca['empty_records']:,}")
    print(f"Corpus characters    : {alpaca['corpus_characters']:,}")
    print(f"Training characters  : {alpaca['train_characters']:,}")
    print(f"Validation characters: {alpaca['validation_characters']:,}")
    print(f"Test characters      : {alpaca['test_characters']:,}")

    print("\n[TRUTHFULQA]")

    print(f"Raw rows             : {truthfulqa['raw_rows']:,}")
    print(f"Valid pairs          : {truthfulqa['valid_pairs']:,}")
    print(f"Invalid rows         : {truthfulqa['invalid_rows']:,}")
    print(f"Identical pairs      : {truthfulqa['identical_pairs']:,}")
    print(f"Training pairs       : {truthfulqa['train_pairs']:,}")
    print(f"Test pairs           : {truthfulqa['test_pairs']:,}")
    print(f"Question overlap     : {truthfulqa['question_overlap_count']:,}")

    print("\n[THEORETICAL BASELINE]")

    print(f"Vocabulary size      : {metadata['vocab_size']}")
    print(f"Uniform loss         : {metadata['uniform_baseline_loss']:.6f}")

    print("\n[ARTIFACTS]")

    print(f"Metadata saved to: {PROCESSED_DATA_DIR / 'dataset_metadata.json'}")

    print("\nDataset preparation: COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    main()
