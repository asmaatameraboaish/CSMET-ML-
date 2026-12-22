import { useEffect, useState } from "react";

async function api(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.error || "Request failed.");
    err.status = res.status;
    throw err;
  }
  return data;
}

export default function GmailPanel() {
  const [status, setStatus] = useState(null); // { configured, connected }
  const [limit, setLimit] = useState(50);
  const [emails, setEmails] = useState(null);
  const [summary, setSummary] = useState(null);
  const [filter, setFilter] = useState("all");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api("/api/gmail/status")
      .then(setStatus)
      .catch(() => setError("Cannot reach the server. Make sure the backend is running."));
  }, []);

  async function connect() {
    setError("");
    try {
      const { url } = await api("/api/gmail/login");
      window.location.href = url; // go to Google's consent page
    } catch (err) {
      setError(err.message);
    }
  }

  async function scan() {
    setLoading(true);
    setError("");
    try {
      const data = await api(`/api/gmail/emails?limit=${limit}`);
      setEmails(data.emails);
      setSummary(data.summary);
      setFilter("all");
    } catch (err) {
      if (err.status === 401) setStatus((s) => ({ ...s, connected: false }));
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function disconnect() {
    await api("/api/gmail/logout", { method: "POST" }).catch(() => {});
    setStatus((s) => ({ ...s, connected: false }));
    setEmails(null);
    setSummary(null);
  }

  if (!status) {
    return error ? <p className="error">{error}</p> : <p className="subtitle">Loading...</p>;
  }

  if (!status.connected) {
    return (
      <div className="check">
        <p className="subtitle">
          Connect your Gmail account to classify your inbox. Access is read-only: emails are never
          changed or deleted.
        </p>
        {!status.configured && (
          <p className="error">
            Google credentials are missing. Add <code>backend/credentials.json</code> (see README).
          </p>
        )}
        <button onClick={connect} disabled={!status.configured}>
          Connect Gmail
        </button>
        {error && status.configured && <p className="error">{error}</p>}
      </div>
    );
  }

  const visible = emails ? emails.filter((e) => filter === "all" || e.label === filter) : [];

  return (
    <div>
      <div className="toolbar">
        <label>
          Emails to scan{" "}
          <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
            {[25, 50, 100, 200].map((n) => (
              <option key={n} value={n}>
                Latest {n}
              </option>
            ))}
          </select>
        </label>
        <button onClick={scan} disabled={loading}>
          {loading ? "Scanning..." : "Scan inbox"}
        </button>
        <button className="secondary" onClick={disconnect}>
          Disconnect
        </button>
      </div>

      {error && <p className="error">{error}</p>}

      {summary && (
        <>
          <p className="summary">
            {summary.total} emails: <strong className="spam-text">{summary.spam} spam</strong>,{" "}
            <strong className="ham-text">{summary.ham} ham</strong>
          </p>
          <div className="filters">
            {["all", "spam", "ham"].map((f) => (
              <button
                key={f}
                className={`secondary ${filter === f ? "active" : ""}`}
                onClick={() => setFilter(f)}
              >
                {f === "all" ? "All" : f === "spam" ? "Spam" : "Ham"}
              </button>
            ))}
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>From</th>
                  <th>Subject</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((e) => (
                  <tr key={e.id}>
                    <td className="cell" title={e.address}>{e.from}</td>
                    <td className="cell" title={e.subject}>{e.subject}</td>
                    <td className={`tag ${e.label}`}>
                      {e.label === "spam" ? "Spam" : "Ham"} · {(e.confidence * 100).toFixed(0)}%
                    </td>
                  </tr>
                ))}
                {visible.length === 0 && (
                  <tr>
                    <td colSpan={3} className="empty">No emails in this filter.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
