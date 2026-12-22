# -*- coding: utf-8 -*-
"""مصنّف المخلفات الذكي - واجهة Streamlit تعمل بالكامل على الجهاز بدون إنترنت."""
import json
import os

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "waste_model.onnx")
LABELS = json.load(open(os.path.join(BASE, "model", "labels.json"), encoding="utf-8"))
CLASSES = LABELS["classes"]
META = LABELS["meta"]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE, RESIZE = 224, 256

st.set_page_config(page_title="مصنّف المخلفات", page_icon="♻️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Cairo','Segoe UI',Tahoma,sans-serif; }
.stApp { background: linear-gradient(160deg,#f7f9fc 0%,#eef3f8 55%,#e9f0f6 100%); }
.block-container { padding-top: 1.4rem; max-width: 1080px; }
h1, h2, h3, p, div, span, label { direction: rtl; text-align: right; }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display:none !important; }
.hero { background: linear-gradient(120deg,#1f6f5c,#2f9e7f 55%,#39b58f);
        border-radius: 22px; padding: 24px 28px; color: #fff; box-shadow: 0 10px 30px rgba(31,111,92,.22); }
.hero h1 { color:#fff; margin:0 0 6px 0; font-size: 29px; font-weight: 800; }
.hero p { margin:0; opacity:.93; font-size: 15px; }
.result { border-radius: 20px; padding: 22px; color:#fff; box-shadow: 0 8px 26px rgba(16,42,67,.16); }
.result .big { font-size: 32px; font-weight: 800; margin: 2px 0 2px 0; }
.result .sub { font-size: 15px; opacity: .92; }
.pill { display:inline-block; background: rgba(255,255,255,.22); border-radius: 999px;
        padding: 4px 14px; font-size: 14px; margin-top: 12px; }
.bar-row { margin: 10px 0; }
.bar-top { display:flex; justify-content: space-between; align-items:center; font-size: 14px; color:#1f2d3d; margin-bottom: 4px; }
.bar-name { display:flex; align-items:center; gap:8px; }
.dot { width:10px; height:10px; border-radius:50%; display:inline-block; }
.bar-bg { background:#edf1f6; border-radius: 999px; height: 12px; overflow: hidden; }
.bar-fill { height: 12px; border-radius: 999px; }
.note { background:#fff8e6; border:1px solid #ffe2a8; color:#7a5a12; border-radius: 14px;
        padding: 12px 16px; font-size: 14px; }
.small { color:#63758c; font-size: 13px; }
[data-testid="stFileUploaderDropzone"] { background:#f6f9fc; border:1.5px dashed #b9cde0; border-radius:16px;
        padding:16px; display:flex; align-items:center; justify-content:center; }
[data-testid="stFileUploaderDropzone"] * { color:#2b3d52 !important; }
[data-testid="stFileUploaderDropzone"] button { background:#1f6f5c !important; color:#fff !important; border:0; border-radius:10px; }
[data-testid="stFileUploaderDropzoneInstructions"] { display:none !important; }
[data-testid="stFileUploaderDropzone"] button p { display:none !important; }
[data-testid="stFileUploaderDropzone"] button div[data-testid="stMarkdownContainer"]::after {
        content:"اختار صورة من جهازك"; font-family:'Cairo','Segoe UI',Tahoma,sans-serif; font-size:14px; color:#fff; }
[data-testid="stFileUploaderDropzone"] button span[data-testid="stIconMaterial"] { color:#fff !important; }
.stButton > button { width:100%; border-radius:12px; border:1px solid #dce6ef; background:#fff; color:#24384d;
                     font-family:'Cairo','Segoe UI',Tahoma,sans-serif; font-size:13px; padding:6px 4px; }
.stButton > button:hover { border-color:#2f9e7f; color:#1f6f5c; background:#f2fbf8; }
[data-testid="stImage"] img { border-radius:14px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 20px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_session():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    return ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])


def preprocess(img):
    """Resize the short side to 256, center crop 224, scale and normalize like training."""
    img = img.convert("RGB")
    w, h = img.size
    s = RESIZE / min(w, h)
    img = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BILINEAR)
    w, h = img.size
    left, top = (w - SIZE) // 2, (h - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def predict(img):
    probs = load_session().run(None, {"image": preprocess(img)})[0][0]
    return np.asarray(probs, dtype=np.float32)


def result_card(probs):
    i = int(np.argmax(probs))
    c = CLASSES[i]
    conf = float(probs[i]) * 100
    st.markdown(
        f'<div class="result" style="background:linear-gradient(135deg,{c["color"]},{c["color"]}cc)">'
        f'<div class="sub">النتيجة</div>'
        f'<div class="big">{c["ar"]}</div>'
        f'<div class="sub">{c["en"]}</div>'
        f'<div class="pill">نسبة الثقة {conf:.1f}%</div></div>',
        unsafe_allow_html=True,
    )
    if conf < 55:
        st.markdown('<div class="note" style="margin-top:12px">الثقة منخفضة في الصورة دي. جرّب صورة واضحة '
                    'لصنف واحد على خلفية فاتحة، أو صوّر الحاجة من قريب.</div>', unsafe_allow_html=True)


def bars(probs):
    order = np.argsort(probs)[::-1]
    rows = []
    for i in order:
        c = CLASSES[int(i)]
        p = float(probs[i]) * 100
        rows.append(
            f'<div class="bar-row"><div class="bar-top">'
            f'<span class="bar-name"><span class="dot" style="background:{c["color"]}"></span>{c["ar"]}</span>'
            f'<span>{p:.1f}%</span></div>'
            f'<div class="bar-bg"><div class="bar-fill" style="width:{max(p,1.2):.1f}%;background:{c["color"]}"></div></div></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


st.markdown(
    '<div class="hero"><h1>مصنّف المخلفات الذكي</h1>'
    '<p>ارفع صورة لمخلف واحد، والموديل يقولك نوعه ونسبة ثقته. المشروع شغال على جهازك بدون إنترنت.</p></div>',
    unsafe_allow_html=True,
)
st.write("")

left, right = st.columns([1.02, 1], gap="large")

with right:
    with st.container(border=True):
        st.markdown("**ارفع صورة من جهازك**")
        up = st.file_uploader("JPG أو PNG", type=["jpg", "jpeg", "png", "webp", "bmp"], label_visibility="collapsed")
        st.markdown('<div class="small">اسحب الصورة هنا أو اضغط الزرار، وبعدها النتيجة تظهر على طول.</div>',
                    unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**أو جرّب صورة جاهزة من الداتا**")
        if "sample" not in st.session_state:
            st.session_state.sample = None
        for r in range(0, 6, 3):
            cols = st.columns(3)
            for col, c in zip(cols, CLASSES[r:r + 3]):
                path = os.path.join(BASE, "samples", c["key"] + ".jpg")
                with col:
                    if os.path.exists(path):
                        st.image(path, width="stretch")
                    if st.button(c["ar"], key="s_" + c["key"]):
                        st.session_state.sample = path

image = None
if up is not None:
    image = Image.open(up)
elif st.session_state.sample:
    image = Image.open(st.session_state.sample)

with left:
    if image is None:
        with st.container(border=True):
            st.markdown("### منتظر صورة")
            st.markdown('<div class="small">اختار صورة من اليمين أو اضغط على صنف جاهز. '
                        'النتيجة هتظهر هنا فورًا مع نسبة الثقة ورسمة باحتمالات كل الأصناف.</div>',
                        unsafe_allow_html=True)
    else:
        st.image(image, width="stretch")
        st.markdown('<div class="small" style="margin-bottom:8px">الصورة اللي هتتحلل</div>', unsafe_allow_html=True)
        with st.spinner("بيحلل الصورة..."):
            probs = predict(image)
        result_card(probs)
        st.write("")
        with st.container(border=True):
            st.markdown("**احتمالات كل الأصناف**")
            bars(probs)

st.write("")
with st.expander("إزاي الموديل بيشتغل؟"):
    st.markdown(f"""
<div style="direction:rtl;text-align:right">
<b>الموديل:</b> {META['model']} اتدرب على داتا {META['dataset']}.<br>
<b>المعمارية:</b> شبكة CNN جاهزة (EfficientNet-B0) اتدربت قبل كده على ImageNet، استخدمناها كـ feature extractor،
وبعدها اتدرب رأس تصنيف (طبقة مخفية 256 + طبقة إخراج 6 أصناف) على صور المخلفات.<br>
<b>الدقة على مجموعة اختبار منفصلة ({META['test_n']} صورة):</b> {META['test_accuracy']*100:.1f}%،
و macro F1 = {META['test_macro_f1']:.3f}.<br>
<b>المعايرة:</b> الصورة بتتحول لمقاس {META['input']} بنفس طريقة التدريب، والموديل بيرجع احتمال لكل صنف.
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="small" style="margin-top:16px;text-align:center">مشروع مادة Machine Learning · تصنيف المخلفات بالصور</div>',
            unsafe_allow_html=True)
