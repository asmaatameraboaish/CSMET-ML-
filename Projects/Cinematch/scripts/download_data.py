"""Download MovieLens 1M only from the official GroupLens endpoint."""
from __future__ import annotations
import shutil
import sys
import zipfile
from pathlib import Path
import certifi
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_RAW, ensure_directories
from src.data import assert_raw_files

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"

def main() -> None:
    ensure_directories()
    try:
        assert_raw_files(DATA_RAW)
        print(f"Dataset already present: {DATA_RAW}")
        return
    except FileNotFoundError:
        pass
    archive = DATA_RAW.parent / "ml-1m.zip"
    print(f"Downloading official MovieLens 1M archive from {URL}")
    try:
        with requests.get(URL, stream=True, timeout=60, verify=certifi.where()) as response:
            response.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(DATA_RAW.parent)
        # Archive always contains ml-1m; do not overwrite an existing extracted dataset.
        assert_raw_files(DATA_RAW)
    except Exception as exc:
        raise RuntimeError("Automatic download failed. Download ml-1m.zip from https://grouplens.org/datasets/movielens/1m/, extract it so data/raw/ml-1m/ contains ratings.dat, movies.dat, users.dat, then rerun.") from exc
    finally:
        if archive.exists(): archive.unlink()
    print(f"MovieLens 1M ready in {DATA_RAW}")

if __name__ == "__main__": main()

