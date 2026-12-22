"""Reusable evaluation helpers; training persists the same metrics in models/model_metrics.json."""
import json
from pathlib import Path
from src.train import MODELS

def load_metrics():
    path = MODELS / "model_metrics.json"
    if not path.exists():
        raise FileNotFoundError("Evaluation metrics are missing. Run `python -m src.train` first.")
    return json.loads(path.read_text(encoding="utf-8"))
