"""Download only the official MovieLens 32M metadata needed for CineMatch discovery."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import certifi
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_EXPANDED, ensure_directories
from src.catalog import expanded_catalog_available

URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
METADATA = {"ml-32m/movies.csv": "movies.csv", "ml-32m/links.csv": "links.csv"}

def main() -> None:
    ensure_directories()
    if expanded_catalog_available(DATA_EXPANDED):
        print(f"Expanded catalog metadata already present: {DATA_EXPANDED}")
        return
    archive = DATA_EXPANDED.parent / "ml-32m.zip"
    if archive.exists():
        archive.unlink()
    print(f"Downloading official MovieLens 32M archive from {URL}")
    try:
        with requests.get(URL, stream=True, timeout=120, verify=certifi.where()) as response:
            response.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        with zipfile.ZipFile(archive) as zipped:
            for source, target in METADATA.items():
                with zipped.open(source) as input_file, (DATA_EXPANDED / target).open("wb") as output_file:
                    output_file.write(input_file.read())
    except Exception as exc:
        raise RuntimeError("Expanded catalog download failed. The existing 1M application remains usable; retry this command when the official GroupLens archive is reachable.") from exc
    finally:
        if archive.exists():
            archive.unlink()
    if not expanded_catalog_available(DATA_EXPANDED):
        raise RuntimeError("The 32M archive did not contain the required movies.csv and links.csv files.")
    print(f"Expanded metadata ready in {DATA_EXPANDED}; ratings.csv was intentionally not extracted or used to retrain the 1M benchmark.")

if __name__ == "__main__":
    main()
