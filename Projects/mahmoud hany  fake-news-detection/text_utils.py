"""
Text cleaning helpers shared by train.py, app.py and the notebook.

Keeping the cleaning in one module guarantees that the text the model was trained
on and the text the app feeds it go through exactly the same steps.
"""

import html
import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
SPACES_RE = re.compile(r"\s+")

# Source markers that leak the label. The real articles in this dataset are Reuters
# wire copies and usually start with a dateline such as "WASHINGTON (Reuters) -".
# The fake articles were scraped from web pages and often carry "featured image via".
# A model can learn those markers instead of learning the language, so train.py
# measures how much of the accuracy comes from them.
LEAKY_PATTERNS = [
    r"\breuters\b",
    r"\bfeatured image via\b[^.]*",
    r"\bimage courtesy\b[^.]*",
    r"\bimage via\b[^.]*",
    r"\bgetty images\b",
    r"\bread more\b[^.]*",
    r"\bfollow us\b[^.]*",
    r"\bsubscribe\b[^.]*",
    r"\badvertisement\b",
    r"\bvia\b",
]


def clean_text(text: str) -> str:
    """Lowercase the text and keep only English letters and single spaces.

    Steps:
      1. html.unescape  - turn &amp; into &, &quot; into " and so on
      2. lowercase      - "Trump" and "trump" become the same token
      3. remove URLs    - links carry no meaning for the classifier
      4. remove HTML    - tags left over from web scraping
      5. remove anything that is not a letter or a space (digits, punctuation)
      6. collapse spaces
    """
    text = html.unescape(str(text))
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = SPACES_RE.sub(" ", text)
    return text.strip()


def strip_source_markers(cleaned_text: str) -> str:
    """Remove publisher markers from an already cleaned text (leakage experiment)."""
    out = cleaned_text
    for pattern in LEAKY_PATTERNS:
        out = re.sub(pattern, " ", out)
    return SPACES_RE.sub(" ", out).strip()
