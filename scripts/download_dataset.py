"""
Download the Hard Hat Detection dataset from Kaggle into data/raw.

Dataset: https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection
(5,000 PNG images with Pascal VOC XML annotations; licence: CC0 Public Domain)

Usage
-----
    python scripts/download_dataset.py

If the anonymous download fails, create a Kaggle API token
(kaggle.com -> Settings -> API -> Create New Token) and retry, or download the
zip manually and extract it so that data/raw/annotations and data/raw/images exist.
"""

import shutil
import sys
import time
from pathlib import Path

import kagglehub

DATASET = "andrewmvd/hard-hat-detection"
DST = Path(__file__).resolve().parent.parent / "data" / "raw"


def download_with_retry(retries: int = 20) -> Path:
    """kagglehub resumes partial downloads, so retrying survives flaky connections."""
    for attempt in range(1, retries + 1):
        try:
            return Path(kagglehub.dataset_download(DATASET))
        except Exception as e:  # network errors (ChunkedEncodingError, timeouts, ...)
            print(f"Attempt {attempt}/{retries} failed: {type(e).__name__}. Retrying in 10 s...")
            time.sleep(10)
    raise SystemExit("Download failed. See the docstring for the manual download option.")


def main() -> None:
    retries = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    cache_path = download_with_retry(retries)
    print(f"Downloaded to cache: {cache_path}")
    DST.mkdir(parents=True, exist_ok=True)
    for item in cache_path.iterdir():
        target = DST / item.name
        if target.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    print(f"Dataset copied to {DST.resolve()}")
    for sub in ("annotations", "images"):
        d = DST / sub
        if d.is_dir():
            print(f"  {sub}: {sum(1 for _ in d.iterdir())} files")


if __name__ == "__main__":
    main()
