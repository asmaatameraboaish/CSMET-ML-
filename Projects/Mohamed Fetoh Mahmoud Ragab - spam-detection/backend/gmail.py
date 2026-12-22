"""Gmail integration: OAuth login (read-only) + classify inbox emails with the spam model."""
import base64
import html as html_lib
import os
import re
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path

from flask import Blueprint, jsonify, redirect, request

BASE = Path(__file__).parent
CLIENT_SECRET = BASE / "credentials.json"   # downloaded from Google Cloud Console
TOKEN_PATH = BASE / "token.json"            # created after you log in
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]  # read-only: nothing is modified
REDIRECT_URI = os.environ.get("GMAIL_REDIRECT_URI", "http://localhost:5173/api/gmail/callback")
MAX_EMAILS = 200

# Allow OAuth over plain http for local development only
os.environ.setdefault("OAUTHLIB_INSECURE_TRANSPORT", "1")
os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

_pending = {}  # holds the OAuth flow between /login and /callback (single local user)


# ---------- helpers ----------
def _b64(data):
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", errors="replace")


def strip_html(raw):
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html_lib.unescape(raw)).strip()


def extract_text(payload):
    """Plain-text body of a Gmail message payload (falls back to stripped HTML)."""
    plain, html_parts = [], []

    def walk(part):
        mime = part.get("mimeType", "")
        data = part.get("body", {}).get("data")
        if data and mime == "text/plain":
            plain.append(_b64(data))
        elif data and mime == "text/html":
            html_parts.append(_b64(data))
        for sub in part.get("parts") or []:
            walk(sub)

    walk(payload or {})
    if plain:
        return re.sub(r"\s+", " ", "\n".join(plain)).strip()
    if html_parts:
        return strip_html("\n".join(html_parts))
    return ""


def get_credentials():
    if not TOKEN_PATH.exists():
        return None
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            TOKEN_PATH.write_text(creds.to_json())
        except Exception:
            return None
    return creds if creds.valid else None


def fetch_messages(service, ids):
    """Fetch full messages in small batches (much faster than one request each)."""
    results = {}

    def callback(request_id, response, exception):
        if exception is None:
            results[request_id] = response

    for i in range(0, len(ids), 25):
        batch = service.new_batch_http_request(callback=callback)
        for mid in ids[i:i + 25]:
            batch.add(service.users().messages().get(userId="me", id=mid, format="full"), request_id=mid)
        batch.execute()
    return [results[m] for m in ids if m in results]


def format_date(value):
    try:
        return parsedate_to_datetime(value).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return value or ""


# ---------- routes ----------
def create_blueprint(classify):
    bp = Blueprint("gmail", __name__, url_prefix="/api/gmail")

    @bp.get("/status")
    def status():
        return jsonify(configured=CLIENT_SECRET.exists(), connected=get_credentials() is not None)

    @bp.get("/login")
    def login():
        if not CLIENT_SECRET.exists():
            return jsonify(error="backend/credentials.json not found. See the README for the Google setup."), 400
        from google_auth_oauthlib.flow import Flow

        flow = Flow.from_client_secrets_file(str(CLIENT_SECRET), scopes=SCOPES, redirect_uri=REDIRECT_URI)
        url, _state = flow.authorization_url(access_type="offline", prompt="consent")
        _pending["flow"] = flow
        return jsonify(url=url)

    @bp.get("/callback")
    def callback():
        flow = _pending.pop("flow", None)
        if flow is None or request.args.get("error") or not request.args.get("code"):
            return redirect("/?tab=gmail")
        flow.fetch_token(code=request.args["code"])
        TOKEN_PATH.write_text(flow.credentials.to_json())
        return redirect("/?tab=gmail")

    @bp.post("/logout")
    def logout():
        TOKEN_PATH.unlink(missing_ok=True)
        return jsonify(ok=True)

    @bp.get("/emails")
    def emails():
        creds = get_credentials()
        if creds is None:
            return jsonify(error="Not connected to Gmail."), 401
        try:
            limit = max(1, min(int(request.args.get("limit", 50)), MAX_EMAILS))
        except ValueError:
            limit = 50

        try:
            from googleapiclient.discovery import build

            service = build("gmail", "v1", credentials=creds, cache_discovery=False)
            ids, page = [], None
            while len(ids) < limit:
                resp = service.users().messages().list(
                    userId="me", labelIds=["INBOX"], maxResults=min(100, limit - len(ids)), pageToken=page
                ).execute()
                ids += [m["id"] for m in resp.get("messages", [])]
                page = resp.get("nextPageToken")
                if not page:
                    break
            messages = fetch_messages(service, ids)
        except Exception as exc:
            return jsonify(error=f"Gmail request failed: {exc}"), 502

        items = []
        for msg in messages:
            payload = msg.get("payload", {})
            headers = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}
            subject = headers.get("subject", "(no subject)")
            name, addr = parseaddr(headers.get("from", ""))
            body = extract_text(payload) or msg.get("snippet", "")
            label, confidence = classify(f"{subject}. {body[:3000]}")
            items.append({
                "id": msg["id"],
                "from": name or addr or "(unknown)",
                "address": addr,
                "subject": subject,
                "date": format_date(headers.get("date", "")),
                "label": label,
                "confidence": round(confidence, 4),
            })

        spam = sum(1 for i in items if i["label"] == "spam")
        return jsonify(emails=items, summary={"total": len(items), "spam": spam, "ham": len(items) - spam})

    return bp
