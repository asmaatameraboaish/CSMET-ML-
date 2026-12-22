const { useState } = React;

const API_BASE = window.location.protocol.startsWith("http")
  ? window.location.origin
  : "http://127.0.0.1:8000";

const SPAM_SAMPLE =
  "URGENT! Congratulations! You won a $1,000 Walmart gift card and a free iPhone. This offer expires in 2 hours. Click here now to claim your prize: http://bit.ly/claim-reward-now";

const HAM_SAMPLE =
  "Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat...";

function Header() {
  return (
    <header className="app-header">
      <div className="header-brand">
        <div className="brand-icon" aria-hidden="true">
          <svg
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <rect x="2" y="4" width="20" height="16" rx="3" />
            <path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7" />
          </svg>
        </div>
        <div>
          <h1 className="app-title">Email Spam Detector</h1>
        </div>
      </div>
    </header>
  );
}

function EmailInputCard({
  message,
  validationError,
  isLoading,
  onChangeMessage,
  onLoadSample,
  onClear,
  onSubmit,
}) {
  return (
    <section className="card input-card" aria-labelledby="input-heading">
      <div className="card-header">
        <div>
          <h2 id="input-heading" className="card-title">
            Email Message
          </h2>
          <p className="card-desc">
            Paste a message below or load a sample to classify.
          </p>
        </div>
        <div className="quick-fill-group">
          <button
            type="button"
            className="btn btn-chip"
            onClick={() => onLoadSample(SPAM_SAMPLE)}
          >
            Load Spam Sample
          </button>
          <button
            type="button"
            className="btn btn-chip"
            onClick={() => onLoadSample(HAM_SAMPLE)}
          >
            Load Safe Email Sample
          </button>
        </div>
      </div>

      <form className="input-form" onSubmit={onSubmit} noValidate>
        <div className="form-group">
          <textarea
            id="email-message"
            aria-label="Email Message"
            className="form-textarea"
            rows="5"
            placeholder="Paste or type the email message here..."
            value={message}
            onChange={(e) => onChangeMessage(e.target.value)}
            required
          />
        </div>

        {validationError && (
          <div className="alert alert-warning" role="alert">
            <span className="alert-icon" aria-hidden="true">
              !
            </span>
            <span>{validationError}</span>
          </div>
        )}

        <div className="form-actions">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={isLoading}
          >
            {isLoading && <span className="spinner" aria-hidden="true" />}
            <span>{isLoading ? "Analyzing..." : "Analyze Email"}</span>
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onClear}
          >
            Clear
          </button>
        </div>
      </form>
    </section>
  );
}

function ResultCard({ result, apiError }) {
  const isSpam = result && String(result.prediction).toLowerCase() === "spam";
  const clamped = result
    ? Math.max(0, Math.min(1, Number(result.confidence) || 0))
    : 0;
  const percent = Math.round(clamped * 1000) / 10;
  const indicators =
    result && Array.isArray(result.indicators) && result.indicators.length > 0
      ? result.indicators
      : ["Classification completed using TF-IDF feature weights."];

  return (
    <section className="card result-card" aria-labelledby="result-heading">
      <div className="card-header">
        <div>
          <h2 id="result-heading" className="card-title">
            Analysis Result
          </h2>
          <p className="card-desc">
            Classification verdict and confidence breakdown.
          </p>
        </div>
      </div>

      {apiError && (
        <div className="alert alert-error" role="alert">
          <span className="alert-icon" aria-hidden="true">
            !
          </span>
          <div>
            <strong className="alert-title">Connection Error</strong>
            <p className="alert-message">{apiError}</p>
          </div>
        </div>
      )}

      {!result ? (
        <div className="result-empty">
          <div className="empty-illustration" aria-hidden="true">
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
              <path d="m9 12 2 2 4-4" />
            </svg>
          </div>
          <h3>Ready to Inspect</h3>
          <p>
            Enter a message and click <strong>Analyze Email</strong> to see the
            prediction, confidence score, and detected indicators.
          </p>
        </div>
      ) : (
        <div className="result-content" aria-live="polite">
          <div className={`verdict-banner ${isSpam ? "is-spam" : "is-ham"}`}>
            <div className="verdict-label-group">
              <span className="verdict-caption">Classification</span>
              <span
                className={`prediction-badge ${
                  isSpam ? "badge-spam" : "badge-ham"
                }`}
              >
                {isSpam ? "SPAM" : "NOT SPAM / SAFE"}
              </span>
            </div>
            <p className="verdict-summary">
              {isSpam
                ? "This message exhibits patterns commonly associated with spam or phishing."
                : "This message appears legitimate and safe based on the model's analysis."}
            </p>
          </div>

          <div className="confidence-block">
            <div className="confidence-header">
              <span className="confidence-label">Confidence Score</span>
              <span className="confidence-value">{percent}%</span>
            </div>
            <div
              className="progress-track"
              role="progressbar"
              aria-valuemin="0"
              aria-valuemax="100"
              aria-valuenow={Math.round(percent)}
            >
              <div
                className={`progress-fill ${isSpam ? "fill-spam" : "fill-ham"}`}
                style={{ width: `${percent}%` }}
              />
            </div>
          </div>

          <div className="indicators-block">
            <h3 className="indicators-title">Key Detected Indicators</h3>
            <ul className="indicators-list">
              {indicators.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}

function SessionHistory({ history, onClearHistory }) {
  return (
    <section className="card history-card" aria-labelledby="history-heading">
      <div className="card-header history-header">
        <div>
          <h2 id="history-heading" className="card-title">
            Session History
          </h2>
          <p className="card-desc">Recently analyzed messages in this session.</p>
        </div>
        {history.length > 0 && (
          <button
            type="button"
            className="btn btn-chip"
            onClick={onClearHistory}
          >
            Clear History
          </button>
        )}
      </div>

      {history.length === 0 ? (
        <div className="history-empty">
          No messages analyzed yet in this session.
        </div>
      ) : (
        <div className="history-table-wrapper">
          <table className="history-table">
            <thead>
              <tr>
                <th scope="col">Message Snippet</th>
                <th scope="col">Prediction</th>
                <th scope="col">Confidence</th>
                <th scope="col">Time</th>
              </tr>
            </thead>
            <tbody>
              {history.map((entry) => (
                <tr key={entry.id}>
                  <td className="history-snippet" title={entry.snippet}>
                    {entry.snippet}
                  </td>
                  <td>
                    <span
                      className={`prediction-badge badge-sm ${
                        entry.isSpam ? "badge-spam" : "badge-ham"
                      }`}
                    >
                      {entry.isSpam ? "SPAM" : "SAFE"}
                    </span>
                  </td>
                  <td>{entry.percent}%</td>
                  <td>{entry.timeLabel}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function App() {
  const [message, setMessage] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [apiError, setApiError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);

  const handleLoadSample = (sample) => {
    setMessage(sample);
    setValidationError("");
    setApiError("");
  };

  const handleClear = () => {
    setMessage("");
    setValidationError("");
    setApiError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setValidationError("");
    setApiError("");

    const trimmedMessage = message.trim();
    if (!trimmedMessage) {
      setValidationError("Please enter a message before analyzing.");
      return;
    }

    setIsLoading(true);
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmedMessage,
          body: trimmedMessage,
        }),
      });

      if (!response.ok) {
        let detail = `Server responded with status ${response.status}.`;
        try {
          const errJson = await response.json();
          if (errJson.detail) detail = errJson.detail;
        } catch {
        }
        throw new Error(detail);
      }

      const data = await response.json();
      setResult(data);

      const isSpam = String(data.prediction).toLowerCase() === "spam";
      const percent =
        Math.round(
          Math.max(0, Math.min(1, Number(data.confidence) || 0)) * 1000
        ) / 10;
      const snippet = trimmedMessage.replace(/\s+/g, " ");
      const timeLabel = new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      });

      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          snippet,
          isSpam,
          percent,
          timeLabel,
        },
        ...prev,
      ]);
    } catch (err) {
      const errMsg =
        err instanceof TypeError
          ? `Unable to reach the Python backend at ${API_BASE}/predict. Ensure the server is running.`
          : err.message || "An unexpected error occurred while analyzing the message.";
      setApiError(errMsg);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="page-wrapper">
      <Header />

      <main className="main-grid">
        <EmailInputCard
          message={message}
          validationError={validationError}
          isLoading={isLoading}
          onChangeMessage={setMessage}
          onLoadSample={handleLoadSample}
          onClear={handleClear}
          onSubmit={handleSubmit}
        />

        <ResultCard result={result} apiError={apiError} />
      </main>

      <SessionHistory
        history={history}
        onClearHistory={() => setHistory([])}
      />
    </div>
  );
}

const root = ReactDOM.createRoot(document.getElementById("root"));
root.render(<App />);
