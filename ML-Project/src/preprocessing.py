from __future__ import annotations
import re
from html import unescape

# Preserve negation terms because they change sentiment meaning.
NEGATIONS = {"no", "nor", "not", "never", "n't", "cannot", "n't"}

def clean_text(value: object) -> str:
    """Normalize review text while preserving words, negation, and contractions."""
    if value is None:
        return ""
    text = unescape(str(value)).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
