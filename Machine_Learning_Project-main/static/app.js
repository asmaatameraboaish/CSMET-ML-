/**
 * Frontend logic for Email Spam Detection Web Application
 */

const SAMPLE_EMAILS = {
  spam_ar: {
    subject: "مبروك! تم اختيار بريدك للفوز بجائزة 10,000$ نقداً",
    body: "تنبيه عاجل جداً: مبروك! ربحت جائزة نقدية فورية بقيمة 10,000$ دولار! اضغط فوراً على الرابط http://claim-prize-fast.xyz/win وأدخل بيانات بطاقتك البنكية لاستلام المبلغ قبل انتهاء الوقت!!",
  },
  ham_ar: {
    subject: "ملخص اجتماع الفريق بخصوص مشروع التخرج",
    body: "مرحباً أحمد، مرفق لكم ملاحظات اجتماع يوم الثلاثاء لمناقشة تطورات مشروع التخرج وتحديث النظام. يرجى مراجعة التقرير وإبلاغي بأي تعديلات قبل موعد المحاضرة القادمة. مع خالص التحية.",
  },
  spam_en: {
    subject: "URGENT: Account Suspended - Verify Immediately!",
    body: "FINAL NOTICE: Your bank account has been suspended due to unusual activity! Click https://secure-verify-login-alert.top/auth right now to confirm your password and claim your $2,500 cash bonus! 100% FREE!!",
  },
  ham_en: {
    subject: "Weekly Sprint Sync & Q4 Budget Review",
    body: "Hi Sarah, attached are the meeting notes from Monday's sync regarding the API Migration project. Could you review Pull Request #4012 before tomorrow's standup at 11:00 AM? Thanks in advance!",
  },
};

const BATCH_SAMPLES = [
  "مبروك! اربح 5000 دولار يومياً من المنزل بدون خبرة! سجل مجاناً الآن عبر http://free-crypto-double.biz/join",
  "صباح الخير سارة، تذكير بموعد الاجتماع الأسبوعي للفريق غداً الساعة 10:00 صباحاً لمراجعة الميزانية.",
  "URGENT ACTION REQUIRED: Update your credit card billing details at https://parcel-fee-customs.online/pay to avoid account suspension!",
  "Hi Omar, all unit tests are passing on the Mobile App v2.4 branch. Ready to merge whenever you approve.",
  "عرض حصري لفترة محدودة! خصم 90% على الساعات الفاخرة مع شحن مجاني، اطلب الآن قبل نفاد الكمية!!",
  "تذكير من المكتبة الجامعية: يرجى إعادة الكتاب المستعار قبل نهاية دوام يوم الخميس. شكراً لتعاونكم.",
];

const I18N = {
  ar: {
    appTitle: "نظام اكتشاف الرسائل المزعجة الذكي",
    appSubtitle: "Email Spam Detection — Naive Bayes & Logistic Regression + TF-IDF",
    kpiTotalEmails: "إجمالي بيانات التدريب",
    kpiBestAcc: "أعلى دقة (Accuracy)",
    kpiBestF1: "مقياس F1-Score",
    kpiVocab: "حجم قاموس الكلمات (TF-IDF)",
    tabClassifier: "فحص وتصنيف الرسائل",
    tabMetrics: "مقاييس التقييم والمقارنة",
    tabBatch: "الفلترة الجماعية (Inbox)",
    tabDataset: "البيانات وإعادة التدريب",
    composeTitle: "اختبر أي رسالة بريد إلكتروني",
    bilingualBadge: "يدعم العربية والإنجليزية",
    trySample: "أمثلة سريعة للتجربة:",
    subjectLabel: "عنوان الرسالة (اختياري)",
    bodyLabel: "محتوى الرسالة",
    modelSelectLabel: "الخوارزمية الأساسية للقرار",
    clearBtn: "مسح",
    classifyBtn: "تصنيف الرسالة الآن",
    readyToScanTitle: "جاهز لتحليل الرسائل",
    readyToScanDesc: "اختر أحد الأمثلة السريعة أو الصق نص رسالة لعرض التصنيف ونسبة الاحتمال، خطوات تجهيز النص، والكلمات المؤثرة في القرار.",
    confidenceLabel: "درجة الثقة",
    influentialWordsTitle: "الكلمات الأكثر تأثيراً في قرار النموذج",
    preprocessingTitle: "تجهيز النصوص قبل التصنيف (Text Preprocessing)",
    cleanedTokensLabel: "النص بعد التنظيف وإزالة كلمات التوقف:",
    historyTitle: "سجل الفحوصات الأخيرة في هذه الجلسة",
    clearHistory: "مسح السجل",
    metricsHeading: "مقارنة أداء الخوارزميات ومقاييس التقييم",
    metricsSubheading: "تقييم شامل على مجموعة الاختبار المعزولة (Stratified Test Split) باستخدام مقاييس Accuracy, Precision, Recall, F1-score ومصفوفة الالتباس.",
    topSpamWordsTitle: "أقوى الكلمات الدالة على الرسائل المزعجة (Spam Indicators)",
    topHamWordsTitle: "أقوى الكلمات الدالة على الرسائل الطبيعية (Ham Indicators)",
    batchTitle: "فلترة صندوق الوارد الجماعية (Batch Spam Filter)",
    batchSubtitle: "أدخل عدة رسائل (رسالة واحدة في كل سطر) لتصنيفها دفعة واحدة وعزل الرسائل غير المرغوب فيها.",
    loadBatchSample: "تعبئة 6 رسائل تجريبية",
    runBatchBtn: "تشغيل الفلتر الجماعي",
    retrainTitle: "إعدادات التدريب وضبط المعاملات",
    testSplitLabel: "نسبة بيانات الاختبار (Test Split):",
    resetDefaultBtn: "استعادة البيانات الافتراضية",
    retrainNowBtn: "إعادة تدريب النموذجين",
    uploadCsvTitle: "رفع مجموعة بيانات خارجية (CSV)",
    uploadAndTrainBtn: "رفع الملف والتدريب",
    datasetExplorerTitle: "مستكشف رسائل التدريب",
  },
  en: {
    appTitle: "Intelligent Email Spam Detection",
    appSubtitle: "Machine Learning Text Classification — Naive Bayes & Logistic Regression",
    kpiTotalEmails: "Total Dataset Emails",
    kpiBestAcc: "Best Accuracy",
    kpiBestF1: "Best F1-Score",
    kpiVocab: "TF-IDF Vocabulary Size",
    tabClassifier: "Live Email Classifier",
    tabMetrics: "Evaluation Metrics",
    tabBatch: "Batch Inbox Filter",
    tabDataset: "Dataset & Retraining",
    composeTitle: "Classify an Email Message",
    bilingualBadge: "Supports English & Arabic",
    trySample: "Quick Test Samples:",
    subjectLabel: "Email Subject (Optional)",
    bodyLabel: "Email Body Content",
    modelSelectLabel: "Primary Classification Algorithm",
    clearBtn: "Clear",
    classifyBtn: "Classify Email",
    readyToScanTitle: "Ready to Analyze Emails",
    readyToScanDesc: "Pick a quick sample chip or paste any email message to inspect Spam/Ham probabilities, preprocessing steps, and top contributing words.",
    confidenceLabel: "Confidence",
    influentialWordsTitle: "Top Influential Words in This Message",
    preprocessingTitle: "Text Preprocessing Inspector",
    cleanedTokensLabel: "Cleaned & Normalized Tokens:",
    historyTitle: "Recent Session Scan History",
    clearHistory: "Clear History",
    metricsHeading: "Algorithm Performance & Evaluation Metrics",
    metricsSubheading: "Evaluated on held-out Stratified Test Split using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.",
    topSpamWordsTitle: "Top Learned Spam Indicator Words",
    topHamWordsTitle: "Top Learned Ham Indicator Words",
    batchTitle: "Batch Inbox Spam Filter",
    batchSubtitle: "Paste multiple messages (one per line) to classify them in bulk and isolate unwanted spam.",
    loadBatchSample: "Load 6 Sample Messages",
    runBatchBtn: "Run Batch Filter",
    retrainTitle: "Training & Hyperparameter Controls",
    testSplitLabel: "Test Split Ratio:",
    resetDefaultBtn: "Reset Built-in Dataset",
    retrainNowBtn: "Retrain Both Models",
    uploadCsvTitle: "Upload Custom CSV Dataset",
    uploadAndTrainBtn: "Upload & Train",
    datasetExplorerTitle: "Training Dataset Explorer",
  },
};

let currentLang = "ar";
let dashboardState = null;
let scanHistory = [];

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initSampleButtons();
  initForms();
  initLanguageToggle();
  fetchDashboardState();
  fetchDatasetRows();
});

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(btn.dataset.tab);
      if (target) target.classList.add("active");
    });
  });
}

function initLanguageToggle() {
  const btn = document.getElementById("langToggleBtn");
  btn.addEventListener("click", () => {
    currentLang = currentLang === "ar" ? "en" : "ar";
    const root = document.getElementById("htmlRoot");
    root.lang = currentLang;
    root.dir = currentLang === "ar" ? "rtl" : "ltr";

    const dict = I18N[currentLang];
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (dict[key]) el.textContent = dict[key];
    });
    if (dashboardState) renderDashboardState(dashboardState);
  });
}

function initSampleButtons() {
  document.querySelectorAll("[data-sample]").forEach((chip) => {
    chip.addEventListener("click", () => {
      const sample = SAMPLE_EMAILS[chip.dataset.sample];
      if (!sample) return;
      document.getElementById("emailSubject").value = sample.subject;
      document.getElementById("emailBody").value = sample.body;
      runSinglePrediction();
    });
  });

  document.getElementById("clearBtn").addEventListener("click", () => {
    document.getElementById("emailSubject").value = "";
    document.getElementById("emailBody").value = "";
    document.getElementById("predictionOutput").classList.add("hidden");
    document.getElementById("emptyResultState").classList.remove("hidden");
  });

  document.getElementById("clearHistoryBtn").addEventListener("click", () => {
    scanHistory = [];
    renderHistoryTable();
  });

  document.getElementById("fillBatchSampleBtn").addEventListener("click", () => {
    document.getElementById("batchInput").value = BATCH_SAMPLES.join("\n");
  });
}

function initForms() {
  document.getElementById("classifyForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runSinglePrediction();
  });

  document.getElementById("runBatchBtn").addEventListener("click", runBatchPrediction);

  const splitRange = document.getElementById("splitRange");
  splitRange.addEventListener("input", () => {
    document.getElementById("splitValLabel").textContent = `${splitRange.value}%`;
  });

  document.getElementById("retrainForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await triggerRetrain(false);
  });

  document.getElementById("resetDatasetBtn").addEventListener("click", async () => {
    await triggerRetrain(true);
  });

  document.getElementById("uploadCsvForm").addEventListener("submit", handleCsvUpload);

  document.getElementById("filterLabelSelect").addEventListener("change", fetchDatasetRows);
  document.getElementById("filterLangSelect").addEventListener("change", fetchDatasetRows);
  document.getElementById("datasetSearchInput").addEventListener("input", debounce(fetchDatasetRows, 280));
}

async function fetchDashboardState() {
  try {
    const res = await fetch("/api/state");
    const json = await res.json();
    if (json.ok) {
      dashboardState = json.data;
      renderDashboardState(dashboardState);
    }
  } catch (err) {
    console.error("Failed to fetch state:", err);
  }
}

function renderDashboardState(state) {
  const ds = state.dataset;
  const models = state.models;
  const best = models[ds.best_model] || models.logistic_regression;

  document.getElementById("kpiTotal").textContent = ds.total_messages.toLocaleString();
  document.getElementById("kpiSplitInfo").textContent =
    `Train: ${ds.train_size} | Test: ${ds.test_size} (${ds.spam_ratio}% Spam)`;
  document.getElementById("kpiAccuracy").textContent = `${best.accuracy}%`;
  document.getElementById("kpiBestModelName").textContent = best.name;
  document.getElementById("kpiF1").textContent = `${best.f1_score}%`;
  document.getElementById("kpiPrecisionRecall").textContent =
    `Precision: ${best.precision}% • Recall: ${best.recall}%`;
  document.getElementById("kpiVocab").textContent = ds.vocabulary_size.toLocaleString();
  document.getElementById("activeBestBadge").textContent = `${best.name} (${best.f1_score}% F1)`;

  // Dataset tab distribution
  document.getElementById("distHamCount").textContent = `${ds.ham_count} (${ds.ham_ratio}%)`;
  document.getElementById("distSpamCount").textContent = `${ds.spam_count} (${ds.spam_ratio}%)`;
  document.getElementById("distSpamBar").style.width = `${ds.spam_ratio}%`;
  document.getElementById("activeDatasetNameLabel").textContent = `Dataset: ${ds.dataset_name}`;

  renderModelComparisonCards(models, ds.best_model);
  renderGlobalKeywords(best);
}

function renderModelComparisonCards(models, bestKey) {
  const grid = document.getElementById("modelsComparisonGrid");
  grid.innerHTML = "";

  ["naive_bayes", "logistic_regression"].forEach((key) => {
    const m = models[key];
    if (!m) return;
    const isBest = key === bestKey;
    const cm = m.confusion_matrix;

    const metricRows = [
      { label: "Accuracy (الدقة الكلية)", val: m.accuracy },
      { label: "Precision (دقة التنبؤ الموجب)", val: m.precision },
      { label: "Recall (الاستدعاء / الحساسية)", val: m.recall },
      { label: "F1-Score (المتوسط التوافقي)", val: m.f1_score },
      { label: "ROC-AUC Score", val: m.roc_auc },
    ];

    const barsHtml = metricRows
      .map(
        (r) => `
      <div>
        <div class="metric-row-head">
          <span>${r.label}</span>
          <span>${r.val}%</span>
        </div>
        <div class="metric-bar-bg">
          <div class="metric-bar-fill" style="width:${r.val}%"></div>
        </div>
      </div>`
      )
      .join("");

    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <div class="card-header">
        <h2>${m.name}</h2>
        ${
          isBest
            ? `<span class="badge-ham">الأفضل أداءً (Best F1)</span>`
            : `<span class="badge-neutral">5-Fold CV F1: ${m.cv_f1_mean}%</span>`
        }
      </div>
      <div class="metric-bars">${barsHtml}</div>
      <div class="sub-panel">
        <h3>Confusion Matrix (مصفوفة الالتباس على عينة الاختبار)</h3>
        <div class="cm-grid">
          <div class="cm-cell cm-good">
            <strong>${cm.tn}</strong>
            <span>True Ham (طبيعية صحيحة)</span>
          </div>
          <div class="cm-cell cm-bad">
            <strong>${cm.fp}</strong>
            <span>False Spam (إنذار خاطئ)</span>
          </div>
          <div class="cm-cell cm-bad">
            <strong>${cm.fn}</strong>
            <span>False Ham (مزعجة فائتة)</span>
          </div>
          <div class="cm-cell cm-good">
            <strong>${cm.tp}</strong>
            <span>True Spam (مزعجة مكتشفة)</span>
          </div>
        </div>
      </div>
    `;
    grid.appendChild(card);
  });
}

function renderGlobalKeywords(modelMetrics) {
  const spamWrap = document.getElementById("globalSpamWords");
  const hamWrap = document.getElementById("globalHamWords");

  spamWrap.innerHTML = modelMetrics.top_spam_features
    .map((f) => `<span class="token-pill spam">${escapeHtml(f.term)} <small>(+${f.weight})</small></span>`)
    .join("");

  hamWrap.innerHTML = modelMetrics.top_ham_features
    .map((f) => `<span class="token-pill ham">${escapeHtml(f.term)} <small>(-${f.weight})</small></span>`)
    .join("");
}

async function runSinglePrediction() {
  const subject = document.getElementById("emailSubject").value.trim();
  const text = document.getElementById("emailBody").value.trim();
  const model = document.getElementById("modelSelect").value;
  if (!text && !subject) return;

  const btn = document.getElementById("classifyBtn");
  btn.disabled = true;

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ subject, text, model }),
    });
    const json = await res.json();
    if (!json.ok) {
      alert(json.error || "حدث خطأ أثناء التصنيف");
      return;
    }
    displayPredictionResult(json.result, subject ? `${subject} — ${text}` : text);
  } catch (err) {
    console.error(err);
  } finally {
    btn.disabled = false;
  }
}

function displayPredictionResult(result, rawSnippet) {
  document.getElementById("emptyResultState").classList.add("hidden");
  document.getElementById("predictionOutput").classList.remove("hidden");

  const primary = result.primary_result;
  const isSpam = primary.label === "spam";

  const banner = document.getElementById("verdictBanner");
  banner.className = `verdict-banner ${isSpam ? "is-spam" : "is-ham"}`;

  document.getElementById("verdictTag").textContent = isSpam ? "SPAM DETECTED" : "SAFE HAM EMAIL";
  document.getElementById("verdictTitle").textContent = primary.label_ar;
  document.getElementById("verdictSub").textContent = `بواسطة ${primary.model_name}`;
  document.getElementById("confidenceVal").textContent = `${primary.confidence}%`;

  document.getElementById("spamProbLabel").textContent = `${primary.spam_probability}%`;
  document.getElementById("hamProbLabel").textContent = `${primary.ham_probability}%`;
  document.getElementById("spamProbBar").style.width = `${primary.spam_probability}%`;

  // Both models comparison
  const lr = result.all_models.logistic_regression;
  const nb = result.all_models.naive_bayes;

  const lrVerdictEl = document.getElementById("miniLRVerdict");
  lrVerdictEl.textContent = lr.label === "spam" ? "Spam (مزعجة)" : "Ham (طبيعية)";
  lrVerdictEl.className = `mini-model-verdict ${lr.label === "spam" ? "spam-txt" : "ham-txt"}`;
  document.getElementById("miniLRProb").textContent = `Spam: ${lr.spam_probability}%`;

  const nbVerdictEl = document.getElementById("miniNBVerdict");
  nbVerdictEl.textContent = nb.label === "spam" ? "Spam (مزعجة)" : "Ham (طبيعية)";
  nbVerdictEl.className = `mini-model-verdict ${nb.label === "spam" ? "spam-txt" : "ham-txt"}`;
  document.getElementById("miniNBProb").textContent = `Spam: ${nb.spam_probability}%`;

  // Contributors
  const contribEl = document.getElementById("contributorsList");
  if (primary.top_contributors.length === 0) {
    contribEl.innerHTML = `<span class="sig-pill">لا توجد كلمات مفتاحية معروفة في القاموس</span>`;
  } else {
    contribEl.innerHTML = primary.top_contributors
      .map((c) => {
        const sign = c.direction === "spam" ? "Spam ↑" : "Ham ↑";
        return `<span class="token-pill ${c.direction}">${escapeHtml(c.term)} <small>(${sign} ${c.impact})</small></span>`;
      })
      .join("");
  }

  // Preprocessing details
  const prep = result.preprocessing;
  const sig = prep.signals;
  document.getElementById("signalPills").innerHTML = `
    <span class="sig-pill">اللغة: ${sig.detected_language}</span>
    <span class="sig-pill">الروابط المكتشفة: ${sig.urls_detected}</span>
    <span class="sig-pill">رموز عملات/مبالغ: ${sig.currency_mentions}</span>
    <span class="sig-pill">علامات تعجب (!): ${sig.exclamation_marks}</span>
    <span class="sig-pill">الكلمات بعد التنظيف: ${prep.clean_token_count} من ${prep.raw_token_count}</span>
  `;
  document.getElementById("cleanedTextOutput").textContent = prep.cleaned_text || "(فارغ)";

  // Push to session history
  scanHistory.unshift({
    snippet: rawSnippet.slice(0, 90) + (rawSnippet.length > 90 ? "..." : ""),
    label: primary.label,
    spam_prob: primary.spam_probability,
    nb: nb.label,
    lr: lr.label,
  });
  scanHistory = scanHistory.slice(0, 12);
  renderHistoryTable();
}

function renderHistoryTable() {
  const tbody = document.getElementById("historyTableBody");
  if (scanHistory.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted-center">لم يتم فحص أي رسائل بعد.</td></tr>`;
    return;
  }
  tbody.innerHTML = scanHistory
    .map(
      (item) => `
    <tr>
      <td>${escapeHtml(item.snippet)}</td>
      <td><span class="${item.label === "spam" ? "badge-spam" : "badge-ham"}">${item.label.toUpperCase()}</span></td>
      <td><strong>${item.spam_prob}%</strong></td>
      <td><span class="${item.nb === "spam" ? "badge-spam" : "badge-ham"}">${item.nb.toUpperCase()}</span></td>
      <td><span class="${item.lr === "spam" ? "badge-spam" : "badge-ham"}">${item.lr.toUpperCase()}</span></td>
    </tr>`
    )
    .join("");
}

async function runBatchPrediction() {
  const raw = document.getElementById("batchInput").value.trim();
  if (!raw) return;
  const messages = raw.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  const model = document.getElementById("modelSelect").value;

  const res = await fetch("/api/predict-batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages, model }),
  });
  const json = await res.json();
  if (!json.ok) return;

  document.getElementById("batchSummaryBadges").innerHTML = `
    <span class="sig-pill">الإجمالي: ${json.total}</span>
    <span class="badge-spam">مزعجة (Spam): ${json.spam_count}</span>
    <span class="badge-ham">طبيعية (Ham): ${json.ham_count}</span>
  `;

  const tbody = document.getElementById("batchTableBody");
  tbody.innerHTML = json.results
    .map(
      (r, idx) => `
    <tr>
      <td>${idx + 1}</td>
      <td>${escapeHtml(r.text)}</td>
      <td><span class="${r.label === "spam" ? "badge-spam" : "badge-ham"}">${r.label_ar}</span></td>
      <td><strong>${r.spam_probability}%</strong></td>
      <td>NB: ${r.nb_label.toUpperCase()} | LR: ${r.lr_label.toUpperCase()}</td>
    </tr>`
    )
    .join("");
}

async function triggerRetrain(resetDefault) {
  const btn = document.getElementById("retrainBtn");
  btn.disabled = true;
  try {
    const payload = {
      test_split: Number(document.getElementById("splitRange").value),
      nb_alpha: Number(document.getElementById("alphaInput").value),
      lr_c: Number(document.getElementById("lrCInput").value),
      reset_default: resetDefault,
    };
    const res = await fetch("/api/retrain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const json = await res.json();
    if (json.ok) {
      dashboardState = json.data;
      renderDashboardState(dashboardState);
      fetchDatasetRows();
    }
  } finally {
    btn.disabled = false;
  }
}

async function handleCsvUpload(e) {
  e.preventDefault();
  const fileInput = document.getElementById("csvFileInput");
  const msgEl = document.getElementById("uploadStatusMsg");
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  msgEl.textContent = "جاري رفع الملف وتدريب النموذجين...";
  msgEl.style.color = "#4f46e5";

  try {
    const res = await fetch("/api/upload-dataset", {
      method: "POST",
      body: formData,
    });
    const json = await res.json();
    if (!json.ok) {
      msgEl.textContent = json.error || "فشل رفع الملف";
      msgEl.style.color = "#dc2626";
      return;
    }
    dashboardState = json.data;
    renderDashboardState(dashboardState);
    fetchDatasetRows();
    msgEl.textContent = "تم رفع البيانات وإعادة تدريب النموذجين بنجاح!";
    msgEl.style.color = "#059669";
  } catch (err) {
    msgEl.textContent = "حدث خطأ في الاتصال بالخادم.";
    msgEl.style.color = "#dc2626";
  }
}

async function fetchDatasetRows() {
  const label = document.getElementById("filterLabelSelect").value;
  const lang = document.getElementById("filterLangSelect").value;
  const q = document.getElementById("datasetSearchInput").value;

  const params = new URLSearchParams({ label, lang, q, limit: "35" });
  const res = await fetch(`/api/dataset?${params.toString()}`);
  const json = await res.json();
  if (!json.ok) return;

  const tbody = document.getElementById("datasetTableBody");
  if (!json.rows.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted-center">لا توجد نتائج مطابقة للبحث.</td></tr>`;
    return;
  }

  tbody.innerHTML = json.rows
    .map(
      (row) => `
    <tr>
      <td>${row.id}</td>
      <td><span class="${row.label === "spam" ? "badge-spam" : "badge-ham"}">${row.label.toUpperCase()}</span></td>
      <td>${row.language === "ar" ? "عربي" : "EN"}</td>
      <td>${escapeHtml(row.text)}</td>
      <td>
        <button type="button" class="btn btn-outline btn-sm test-row-btn" data-msg="${escapeAttr(row.text)}">
          فحص
        </button>
      </td>
    </tr>`
    )
    .join("");

  tbody.querySelectorAll(".test-row-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("emailSubject").value = "";
      document.getElementById("emailBody").value = btn.dataset.msg;
      document.querySelector('[data-tab="classifierTab"]').click();
      runSinglePrediction();
    });
  });
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function escapeAttr(str) {
  return escapeHtml(str).replace(/'/g, "&#39;");
}

function debounce(fn, delay) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
}
