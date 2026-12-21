import html
import re

MAX_CHARS = 4000  # body is cut here so training stays fast


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:MAX_CHARS]


def email_to_text(subject: str, body: str) -> str:
    return clean_text((subject or "") + "\n" + (body or ""))
