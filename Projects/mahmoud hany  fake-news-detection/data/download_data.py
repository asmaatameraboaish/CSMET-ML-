#!/usr/bin/env python3
"""
Download the full ISOT Fake and Real News dataset into the data/ folder.

Usage:
    python data/download_data.py

The dataset is the one published by the ISOT research group at the University of
Victoria (Fake.csv = 23,481 fake articles, True.csv = 21,417 real Reuters articles).
It is usually distributed through Kaggle as "Fake and Real News dataset"
(https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).

Kaggle needs an account and an API token, so this script fetches an unmodified public
mirror of the same two files from the Hugging Face hub. The row counts are checked
after the download.

Alternative with the Kaggle CLI (needs your own token in ~/.kaggle/kaggle.json):
    kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset
    unzip fake-and-real-news-dataset.zip -d data
"""

import csv
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

MIRROR = "https://huggingface.co/datasets/genesisqu/fake-real-news/resolve/main"
FILES = {
    "Fake.csv": 23481,
    "True.csv": 21417,
}


def download(name: str) -> Path:
    url = f"{MIRROR}/{name}"
    dest = DATA_DIR / name
    print(f"Downloading {name} ...")
    with urllib.request.urlopen(url, timeout=120) as response, open(dest, "wb") as handle:
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            handle.write(chunk)
    print(f"  saved to {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def count_rows(path: Path) -> int:
    with open(path, newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.reader(handle)) - 1  # minus the header


def main() -> int:
    for name, expected in FILES.items():
        try:
            path = download(name)
        except Exception as error:  # noqa: BLE001
            print(f"Failed to download {name}: {error}")
            return 1
        rows = count_rows(path)
        status = "OK" if rows == expected else "WARNING"
        print(f"  {status}: {rows:,} rows (expected {expected:,})")

    print("\nDone. Now run:  python train.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
