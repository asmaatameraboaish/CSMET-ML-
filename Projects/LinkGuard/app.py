from pathlib import Path
from urllib.parse import urlsplit
import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE = Path(__file__).parent
model = joblib.load(BASE / "model.joblib")
app = FastAPI()

def get_host(url):
    url = url.strip().lower()
    if "://" not in url:
        url = "http://" + url
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        host = ""
    return host.removeprefix("www.")

class Link(BaseModel):
    url: str

@app.get("/")
def home():
    return FileResponse(BASE / "index.html")

@app.post("/predict")
def predict(link: Link):
    host = get_host(link.url)
    if "." not in host:
        return {"error": "Enter a full link, like example.com"}
    proba = dict(zip(model.classes_, model.predict_proba([host])[0]))
    phishing = bool(proba[0] >= 0.5)
    notes = [
        f"Domain length: {len(host)} characters",
        f"Dots: {host.count('.')}, hyphens: {host.count('-')}",
        f"Digits in domain: {sum(c.isdigit() for c in host)}",
    ]
    words = [w for w in ["login", "secure", "verify", "account", "update"] if w in host]
    if words:
        notes.append("Sensitive words: " + ", ".join(words))
    return {"host": host, "phishing": phishing,
            "confidence": round(float(max(proba.values())) * 100, 1), "notes": notes}
