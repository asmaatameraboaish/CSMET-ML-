import { useState } from "react";
import GmailPanel from "./GmailPanel.jsx";

export default function App() {
  const [tab, setTab] = useState(
    new URLSearchParams(window.location.search).get("tab") === "gmail" ? "gmail" : "message"
  );
  const [message, setMessage] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  // History lives only in React state, so it is cleared on page refresh.
  const [history, setHistory] = useState([]);

  async function handleSubmit(e) {
    e.preventDefault();
    const text = message.trim();
    if (!text || loading) return;

    setLoading(true);
    setError("");
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed.");

      setResult(data);
      setHistory((prev) => [
        { id: Date.now(), text, label: data.label, confidence: data.confidence },
        ...prev,
      ]);
      setMessage("");
    } catch (err) {
      setResult(null);
      setError(
        err instanceof TypeError
          ? "Cannot reach the server. Make sure the backend is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  const percent = (n) => `${(n * 100).toFixed(1)}%`;

  return (
    <div className="layout">
      <main className="main">
        <h1>Spam Detector</h1>

        <div className="tabs">
          <button className={`secondary ${tab === "message" ? "active" : ""}`} onClick={() => setTab("message")}>
            Message
          </button>
          <button className={`secondary ${tab === "gmail" ? "active" : ""}`} onClick={() => setTab("gmail")}>
            Gmail inbox
          </button>
        </div>

        {tab === "gmail" ? (
          <GmailPanel />
        ) : (
          <div className="check">
        <p className="subtitle">Paste a message to check whether it is spam or ham.</p>

        <form onSubmit={handleSubmit}>
          <textarea
            value={message}
            onChange={(e) => setMessage(e.target.value)}
            placeholder="Type or paste a message..."
            rows={6}
          />
          <button type="submit" disabled={loading || !message.trim()}>
            {loading ? "Checking..." : "Check message"}
          </button>
        </form>

        {error && <p className="error">{error}</p>}

        {result && (
          <div className={`result ${result.label}`}>
            <strong>{result.label === "spam" ? "Spam" : "Ham (not spam)"}</strong>
            <span>Confidence: {percent(result.confidence)}</span>
          </div>
        )}
          </div>
        )}
      </main>

      <aside className="sidebar">
        <div className="sidebar-header">
          <h2>History</h2>
          {history.length > 0 && (
            <button className="link" onClick={() => setHistory([])}>
              Clear
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <p className="empty">No messages checked yet.</p>
        ) : (
          <ul>
            {history.map((item) => (
              <li key={item.id}>
                <p className="history-text">{item.text}</p>
                <span className={`tag ${item.label}`}>
                  {item.label === "spam" ? "Spam" : "Ham"} · {percent(item.confidence)}
                </span>
              </li>
            ))}
          </ul>
        )}
      </aside>
    </div>
  );
}
