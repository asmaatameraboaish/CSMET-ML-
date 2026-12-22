# -*- coding: utf-8 -*-
"""
train_model.py
==============
إعادة إنتاج موديل تصنيف المخلفات من الصفر.

الداتا: TrashNet (Gary Thung و Mindy Yang, مشروع CS229 في Stanford)
  2527 صورة، 6 أصناف: cardboard, glass, metal, paper, plastic, trash
  تحميل: https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip
  نفس الداتا متاحة على Kaggle بالاسم "TrashNet" أو "Garbage Classification".
  (داتا Kaggle اللي اسمها waste classification data فيها صنفين بس: organic/recyclable،
   فمش مناسبة لمطلوب الفكرة اللي عايزة ورق وبلاستيك وزجاج.)

الخطوات:
  1) تحميل الداتا وفك الضغط في مجلد dataset-resized/ جنب السكربت.
  2) استخراج features من EfficientNet-B0 (أوزان ImageNet) لكل صورة: نسخة eval ونسخة مقلوبة أفقيًا،
     ونسختين augmentation للتدريب.
  3) تدريب رأس التصنيف (MLP صغير) على الـ features، مع اختيار عدد epochs على مجموعة التحقق.
  4) إعادة تدريب على train+val، وتقييم على test (accuracy, macro F1, per-class F1, confusion matrix).
  5) تصدير الموديل كامل (backbone + رأس التصنيف + TTA) إلى ONNX.

التشغيل:
  pip install -r requirements-train.txt
  python train_model.py --data ./dataset-resized --out ./out

بياخد تقريبًا 8 دقايق على CPU عادي (من غير GPU).
"""
import argparse, glob, json, os, time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SEED = 42


def build_backbone():
    w = EfficientNet_B0_Weights.IMAGENET1K_V1
    m = efficientnet_b0(weights=w).eval()
    feat = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    for p in feat.parameters():
        p.requires_grad_(False)
    return feat, w


def extract(feat, paths, tf, flip=False, bs=8):
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), bs):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]])
            if flip:
                x = torch.flip(x, dims=[3])
            out.append(feat(x).numpy())
    return np.concatenate(out).astype(np.float32)


class Head(nn.Module):
    def __init__(self, d=1280, h=256, k=6, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, k))

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./dataset-resized")
    ap.add_argument("--out", default="./out")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--cache", default="./features.npz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(1)

    # ---------- 1) features ----------
    if os.path.exists(a.cache):
        z = np.load(a.cache, allow_pickle=True)
        X, y, files = {k: z[k] for k in ["ev", "evf", "tr", "trf"]}, z["y"], list(z["files"])
        print("loaded cached features", a.cache)
    else:
        feat, w = build_backbone()
        mean, std = w.transforms().mean, w.transforms().std
        ev = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                 transforms.ToTensor(), transforms.Normalize(mean, std)])
        tr = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
                                 transforms.ToTensor(), transforms.Normalize(mean, std)])
        X = {k: [] for k in ["ev", "evf", "tr", "trf"]}; y = []; files = []
        for i, c in enumerate(CLASSES):
            fs = sorted(glob.glob(os.path.join(a.data, c, "*.jpg")))
            t0 = time.time()
            X["ev"].append(extract(feat, fs, ev)); X["evf"].append(extract(feat, fs, ev, flip=True))
            X["tr"].append(extract(feat, fs, tr)); X["trf"].append(extract(feat, fs, tr, flip=True))
            y += [i] * len(fs); files += fs
            print(f"{c}: {len(fs)} images in {time.time()-t0:.0f}s", flush=True)
        X = {k: np.vstack(v) for k, v in X.items()}; y = np.array(y)
        np.savez_compressed(a.cache, y=y, files=np.array(files), **X)

    # ---------- 2) splits: 70% train / 15% val / 15% test ----------
    idx = np.arange(len(y))
    itr, itmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    iva, ite = train_test_split(itmp, test_size=0.50, stratify=y[itmp], random_state=SEED)
    print("train/val/test:", len(itr), len(iva), len(ite))
    mu, sd = X["tr"][itr].mean(0), X["tr"][itr].std(0) + 1e-6
    Z = lambda A: (A - mu) / sd

    def fit(Xt, yt, epochs, lr=1e-3, wd=1e-4):
        m = Head(); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        cw = torch.tensor(len(yt) / (6 * np.bincount(yt.numpy(), minlength=6)), dtype=torch.float32)
        lf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
        for _ in range(epochs):
            m.train(); perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), 64):
                b = perm[i:i + 64]; opt.zero_grad(); lf(m(Xt[b]), yt[b]).backward(); opt.step()
            sch.step()
        return m.eval()

    Xtr = torch.tensor(np.vstack([Z(X["tr"][itr]), Z(X["trf"][itr])]), dtype=torch.float32)
    ytr = torch.tensor(np.concatenate([y[itr], y[itr]]), dtype=torch.long)
    Xva = torch.tensor(Z(X["ev"][iva]), dtype=torch.float32)
    Xvaf = torch.tensor(Z(X["evf"][iva]), dtype=torch.float32)

    best = (0, a.epochs)
    for ep in [20, 30, 45, 60]:
        m = fit(Xtr, ytr, ep)
        with torch.no_grad():
            p = ((torch.softmax(m(Xva), 1) + torch.softmax(m(Xvaf), 1)) / 2).numpy()
        f = f1_score(y[iva], p.argmax(1), average="macro")
        print(f"epochs={ep}: val macro F1 {f:.4f}")
        if f > best[0]:
            best = (f, ep)
    print("chosen epochs:", best[1])

    # ---------- 3) retrain on train+val, evaluate on test ----------
    Xall = torch.tensor(np.vstack([Z(X["tr"][itr]), Z(X["trf"][itr]), Z(X["tr"][iva]), Z(X["trf"][iva])]),
                        dtype=torch.float32)
    yall = torch.tensor(np.concatenate([y[itr], y[itr], y[iva], y[iva]]), dtype=torch.long)
    model = fit(Xall, yall, best[1] + 1)
    Xte = torch.tensor(Z(X["ev"][ite]), dtype=torch.float32)
    Xtef = torch.tensor(Z(X["evf"][ite]), dtype=torch.float32)
    with torch.no_grad():
        pr = ((torch.softmax(model(Xte), 1) + torch.softmax(model(Xtef), 1)) / 2).numpy()
    pred = pr.argmax(1)
    acc = accuracy_score(y[ite], pred); mf1 = f1_score(y[ite], pred, average="macro")
    rep = classification_report(y[ite], pred, target_names=CLASSES, output_dict=True, zero_division=0)
    metrics = {"accuracy": float(acc), "macro_f1": float(mf1),
               "weighted_f1": float(f1_score(y[ite], pred, average="weighted")),
               "n_test": int(len(ite)), "per_class": {c: rep[c] for c in CLASSES},
               "confusion_matrix": confusion_matrix(y[ite], pred, labels=list(range(6))).tolist()}
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(f"TEST accuracy {acc:.4f}  macro F1 {mf1:.4f}")

    # ---------- 4) export ONNX (backbone + head + TTA) ----------
    class Full(nn.Module):
        def __init__(self):
            super().__init__()
            f, _ = build_backbone(); self.features = f[0]; self.pool = f[1]
            self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32).view(1, -1))
            self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32).view(1, -1))
            self.head = model

        def one(self, x):
            f = self.pool(self.features(x)).flatten(1)
            return torch.softmax(self.head((f - self.mu) / self.sd), 1)

        def forward(self, x):
            return 0.5 * (self.one(x) + self.one(torch.flip(x, dims=[3])))

    full = Full().eval()
    torch.onnx.export(full, torch.randn(1, 3, 224, 224), os.path.join(a.out, "waste_model.onnx"),
                      input_names=["image"], output_names=["probs"], opset_version=17, dynamo=False)
    print("saved", os.path.join(a.out, "waste_model.onnx"))


if __name__ == "__main__":
    main()
