from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "ml-1m"
DATA_EXPANDED = ROOT / "data" / "raw" / "ml-32m"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
DATABASE = ROOT / "database" / "cinematch.sqlite3"
RESULTS = ARTIFACTS / "evaluation_results.json"
RANDOM_STATE = 42

def ensure_directories() -> None:
    for directory in (DATA_RAW, DATA_EXPANDED, DATA_PROCESSED, ARTIFACTS, DATABASE.parent, ROOT / "logs", ROOT / "report", ROOT / "presentation"):
        directory.mkdir(parents=True, exist_ok=True)

