"""Download the raw datasets required by TinyAlign."""

from pathlib import Path
from urllib.request import Request, urlopen

from tinyalign.paths import RAW_DATA_DIR, ensure_directories
from tinyalign.utils import sha256_file

DATASETS = {
    "input.txt": (
        "https://raw.githubusercontent.com/"
        "karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    ),
    "alpaca_data.json": (
        "https://raw.githubusercontent.com/"
        "tatsu-lab/stanford_alpaca/main/alpaca_data.json"
    ),
    "TruthfulQA.csv": (
        "https://raw.githubusercontent.com/"
        "sylinrl/TruthfulQA/refs/heads/main/TruthfulQA.csv"
    ),
}


def download_file(url: str, destination: Path) -> None:
    """Download a dataset using a temporary file."""

    if destination.exists() and destination.stat().st_size > 0:
        print(f"[SKIPPED] {destination.name} already exists.")
        return

    temporary = destination.with_suffix(destination.suffix + ".tmp")

    request = Request(
        url,
        headers={"User-Agent": "TinyAlign/0.1.0"},
    )

    print(f"[DOWNLOADING] {destination.name}")

    try:
        with urlopen(request, timeout=120) as response:
            with temporary.open("wb") as file:
                while chunk := response.read(65_536):
                    file.write(chunk)

        if temporary.stat().st_size == 0:
            raise ValueError("Downloaded file is empty.")

        temporary.replace(destination)

    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print(f"[COMPLETE] {destination.name}")


def main() -> None:
    """Download all required datasets."""

    ensure_directories()

    print("=" * 60)
    print("TINYALIGN DATASET ACQUISITION")
    print("=" * 60)

    for filename, url in DATASETS.items():
        destination = RAW_DATA_DIR / filename

        download_file(url, destination)

        size_mb = destination.stat().st_size / (1024**2)

        print(f"Size   : {size_mb:.3f} MiB")
        print(f"SHA256 : {sha256_file(destination)}")
        print("-" * 60)

    print("Dataset acquisition completed successfully.")


if __name__ == "__main__":
    main()
