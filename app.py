
import streamlit as st
import pickle
import re
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="Spam Detector AI",
    page_icon="📧",
    layout="wide"
)

# =========================
# LOAD MODEL
# =========================

with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


# =========================
# TEXT CLEANING
# =========================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text


# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.stApp {
    background-color: #0f172a;
    color: white;
}

.stTextArea textarea {
    background-color: #ffffff !important;
    color: #111827 !important;
    caret-color: #111827 !important;
    border: 2px solid #38bdf8 !important;
}

.stTextArea textarea::placeholder {
    color: #6b7280 !important;
    opacity: 1 !important;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #38bdf8;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 17px;
}

.metric-card {
    background-color: #1e293b;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #334155;
}

.metric-value {
    font-size: 30px;
    font-weight: bold;
    color: #38bdf8;
}

.metric-label {
    color: #cbd5e1;
    font-size: 14px;
}

.result-spam {
    background-color: #450a0a;
    border: 1px solid #ef4444;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    color: #fecaca;
}

.result-ham {
    background-color: #052e16;
    border: 1px solid #22c55e;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    color: #bbf7d0;
}

.stButton button {
    width: 100%;
    background-color: #0284c7;
    color: white;
    border-radius: 10px;
    height: 48px;
    font-size: 17px;
    font-weight: bold;
    border: none;
}

.stButton button:hover {
    background-color: #0369a1;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =========================
# HEADER
# =========================

st.markdown(
    '<div class="main-title">📧 Spam Detector AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent Message Classification Using Machine Learning</div>',
    unsafe_allow_html=True
)

st.write("")
st.write("")


# =========================
# DASHBOARD
# =========================

st.subheader("📊 Model Dashboard")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">96.32%</div>
        <div class="metric-label">Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">100%</div>
        <div class="metric-label">Spam Precision</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">72%</div>
        <div class="metric-label">Spam Recall</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">84%</div>
        <div class="metric-label">Spam F1-Score</div>
    </div>
    """, unsafe_allow_html=True)


# =========================
# CONFUSION MATRIX
# =========================

st.write("")
st.divider()

st.subheader("📈 Confusion Matrix")

st.write(
    "This chart shows how the model performed "
    "when classifying messages in the test dataset."
)

# Results from the model evaluation
confusion_matrix = np.array([
    [966, 0],
    [41, 108]
])

fig, ax = plt.subplots(figsize=(8, 5))

fig.patch.set_facecolor("#0f172a")
ax.set_facecolor("#1e293b")

display = ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix,
    display_labels=["Normal (Ham)", "Spam"]
)

display.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
    values_format="d"
)

ax.set_title(
    "Spam Detection Results",
    color="white",
    fontsize=16,
    pad=15
)

ax.set_xlabel("Predicted Label", color="white", fontsize=12)
ax.set_ylabel("Actual Label", color="white", fontsize=12)

ax.tick_params(colors="white")

for text_item in display.ax_.texts:
    text_item.set_fontsize(16)

fig.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.caption(
    "Rows represent actual classes, while columns represent "
    "the classes predicted by the model."
)

# Explanation of results
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Correct Normal Messages", "966")

with col2:
    st.metric("Correct Spam Messages", "108")

with col3:
    st.metric("Missed Spam Messages", "41")


# =========================
# MESSAGE CLASSIFICATION
# =========================

st.divider()

st.subheader("🔍 Analyze Your Message")

st.write(
    "Enter a message below and let the AI model determine "
    "whether it is Spam or a Normal message."
)

message = st.text_area(
    "Message Content",
    placeholder="Example: Congratulations! You won a free prize...",
    height=150
)

if st.button("🚀 Analyze Message"):

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        cleaned_message = clean_text(message)

        message_vector = vectorizer.transform(
            [cleaned_message]
        )

        prediction = model.predict(message_vector)[0]

        probabilities = model.predict_proba(
            message_vector
        )[0]

        spam_probability = probabilities[1] * 100
        ham_probability = probabilities[0] * 100

        st.divider()

        if prediction == 1:

            st.markdown(f"""
            <div class="result-spam">
                <h1>🚨 SPAM DETECTED</h1>
                <h2>Spam Probability: {spam_probability:.2f}%</h2>
                <p>This message has been classified as suspicious.</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-ham">
                <h1>✅ NORMAL MESSAGE</h1>
                <h2>Normal Probability: {ham_probability:.2f}%</h2>
                <p>This message has been classified as normal.</p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Spam Probability",
                f"{spam_probability:.2f}%"
            )

        with col2:
            st.metric(
                "Normal Probability",
                f"{ham_probability:.2f}%"
            )

        st.caption(
            "Prediction probabilities are model estimates, "
            "not guarantees."
        )


# =========================
# EXAMPLES
# =========================

st.divider()

st.subheader("🧪 Try Sample Messages")

example1, example2 = st.columns(2)

with example1:
    st.info("""
    **Spam Example**

    Congratulations! You have won a free prize.
    Call now to claim your reward!
    """)

with example2:
    st.success("""
    **Normal Example**

    Hey, are you coming to college tomorrow?
    """)


# =========================
# FOOTER
# =========================

st.write("")
st.divider()

st.markdown(
    "<center style='color:#94a3b8;'>"
    "Machine Learning Project | Naive Bayes + TF-IDF"
    "</center>",
    unsafe_allow_html=True
)
