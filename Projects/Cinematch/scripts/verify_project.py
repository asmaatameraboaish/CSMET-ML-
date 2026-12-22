"""Non-training readiness checks that report precisely what is unavailable."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARTIFACTS, DATA_RAW
from src.data import required_files

def main() -> None:
    checks = {"raw_dataset": all(path.exists() for path in required_files(DATA_RAW).values()), "trained_svd": (ARTIFACTS / "svd_model.joblib").exists(), "content_artifact": (ARTIFACTS / "content_model.joblib").exists(), "evaluation_results": (ARTIFACTS / "evaluation_results.json").exists()}
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
    checks["tests_passed"] = tests.returncode == 0
    print(json.dumps(checks, indent=2)); print(tests.stdout or tests.stderr)
    if not checks["tests_passed"]: raise SystemExit(1)

if __name__ == "__main__": main()

