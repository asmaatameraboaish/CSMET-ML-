"""
Train your own sign-language model from the images in Data/
===========================================================
Reads  Data/<sign name>/*.jpg   (one folder per sign, made by datacollection.py)
Writes Model/keras_model.h5  and  Model/labels.txt
which test.py / cvzone's Classifier load directly. No code edits needed.

Run it inside your signenv (TensorFlow 2.15):
    cd Sign-Language-detection
    python train_model.py

Your current Model/ files are copied to Model/old_model_backup_<time>/ first.

Why it looks the way it does
----------------------------
* cvzone's Classifier feeds the model a BGR image resized to 224x224 and scaled
  with  (pixel / 127.0) - 1.  This script loads images with OpenCV (BGR) and
  uses the same scaling, so training matches what test.py does at run time.
* It uses MobileNetV2 pre-trained on ImageNet (the same kind of base network
  Teachable Machine uses), so a few hundred images per sign is enough.
  The first run downloads the ~10 MB pre-trained weights (needs internet).
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TF info spam

import random
import shutil
import sys
import time

import cv2
import numpy as np
import tensorflow as tf

# =============================================================================
# CONFIGURATION
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
MODEL_DIR = os.path.join(BASE_DIR, "Model")
MODEL_PATH = os.path.join(MODEL_DIR, "keras_model.h5")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.txt")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
IMG_SIZE = 224            # cvzone's Classifier always resizes to 224x224
BATCH_SIZE = 32
EPOCHS_HEAD = 15          # stage 1: train only the new classifier layer
EPOCHS_FINE = 10          # stage 2: gently fine-tune the top of MobileNetV2
FINE_TUNE_LAYERS = 40     # how many top MobileNetV2 layers to fine-tune
VAL_SPLIT = 0.2           # fraction of each sign's images held out for testing
SEED = 42
USE_PRETRAINED = True     # False = random weights (much worse; for debugging)
MIN_IMAGES_WARN = 100     # warn if a sign has fewer images than this

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# =============================================================================
# DATA LOADING
# =============================================================================

def display_name(folder_name):
    """'thank you' -> 'Thank you' (the name shown on screen)."""
    return folder_name.capitalize()


def list_images(folder):
    return sorted(
        os.path.join(folder, f) for f in os.listdir(folder)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    )


def read_image(path):
    """Read as BGR (like cv2.VideoCapture) and resize exactly like cvzone."""
    try:
        data = np.fromfile(path, dtype=np.uint8)    # safe for any path chars
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None
    if img is None or img.size == 0:
        return None
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def load_dataset():
    """Return (class_names, x_train, y_train, x_val, y_val)."""
    if not os.path.isdir(DATA_DIR):
        sys.exit(f"Data folder not found: {DATA_DIR}\n"
                 f"Run datacollection.py first to collect images.")

    # One class per sub-folder that actually contains images.
    found = {}
    for name in sorted(os.listdir(DATA_DIR)):
        folder = os.path.join(DATA_DIR, name)
        if os.path.isdir(folder):
            files = list_images(folder)
            if files:
                found[name] = files
            else:
                print(f"  (skipping '{name}': no images yet)")

    class_names = list(found.keys())
    if len(class_names) < 2:
        sys.exit("Need images in at least 2 sign folders to train a model.")

    x_train, y_train, x_val, y_val = [], [], [], []
    print("\nLoading images...")
    for idx, name in enumerate(class_names):
        imgs = [im for im in (read_image(p) for p in found[name])
                if im is not None]
        skipped = len(found[name]) - len(imgs)
        note = f"  ({skipped} unreadable skipped)" if skipped else ""
        warn = "   <-- few images, add more!" if len(imgs) < MIN_IMAGES_WARN else ""
        print(f"  [{idx}] {display_name(name):<14} {len(imgs):>5} images{note}{warn}")

        if len(imgs) < 2:
            sys.exit(f"'{name}' needs at least 2 readable images.")

        random.shuffle(imgs)
        n_val = min(len(imgs) - 1, max(1, int(round(len(imgs) * VAL_SPLIT))))
        for im in imgs[:n_val]:
            x_val.append(im)
            y_val.append(idx)
        for im in imgs[n_val:]:
            x_train.append(im)
            y_train.append(idx)

    return (class_names,
            np.asarray(x_train, dtype=np.uint8), np.asarray(y_train, dtype=np.int32),
            np.asarray(x_val, dtype=np.uint8), np.asarray(y_val, dtype=np.int32))


class BatchSequence(tf.keras.utils.Sequence):
    """
    Feeds batches to the model. Training batches get random augmentation
    (small rotation / zoom / shift / brightness / contrast) so the model copes
    with natural variation. New pixels are filled with white, matching the
    white background of your saved images.
    """

    def __init__(self, x, y, class_weights=None, augment=False):
        super().__init__()
        self.x, self.y = x, y
        self.class_weights = class_weights
        self.augment = augment
        self.order = np.arange(len(x))
        if augment:
            L = tf.keras.layers
            self.aug = tf.keras.Sequential([
                L.RandomRotation(0.04, fill_mode="constant", fill_value=255.0),
                L.RandomZoom(0.15, fill_mode="constant", fill_value=255.0),
                L.RandomTranslation(0.10, 0.10, fill_mode="constant",
                                    fill_value=255.0),
                L.RandomBrightness(0.2, value_range=(0, 255)),
                L.RandomContrast(0.2),
            ])
            np.random.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.x) / BATCH_SIZE))

    def __getitem__(self, i):
        idx = self.order[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
        xb = self.x[idx].astype(np.float32)
        if self.augment:
            xb = self.aug(xb, training=True).numpy()
        xb = (xb / 127.0) - 1.0                       # identical to cvzone
        yb = self.y[idx]
        if self.class_weights is not None:
            return xb, yb, np.asarray([self.class_weights[c] for c in yb],
                                      dtype=np.float32)
        return xb, yb

    def on_epoch_end(self):
        if self.augment:
            np.random.shuffle(self.order)


# =============================================================================
# MODEL
# =============================================================================

def build_model(num_classes):
    try:
        base = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False,
            weights="imagenet" if USE_PRETRAINED else None, pooling="avg")
    except Exception as e:                           # usually: no internet
        sys.exit(f"Could not download the pre-trained MobileNetV2 weights:\n"
                 f"  {e}\nCheck your internet connection and run again.")
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])


def early_stop(patience):
    return tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True)


# =============================================================================
# EVALUATION / SAVING
# =============================================================================

def print_report(model, x_val, y_val, class_names):
    seq = BatchSequence(x_val, y_val, augment=False)
    probs = model.predict(seq, verbose=0)
    pred = probs.argmax(axis=1)
    n = len(class_names)

    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_val, pred):
        cm[t, p] += 1

    acc = float((pred == y_val).mean()) * 100
    print(f"\nValidation accuracy: {acc:.1f}%  ({len(y_val)} held-out images)")
    print("\nPer sign (rows = real sign, columns = what the model said):")
    names = [display_name(c)[:10] for c in class_names]
    print("  " + " " * 12 + " ".join(f"{nm:>10}" for nm in names))
    for i, row in enumerate(cm):
        total = row.sum()
        pct = 100 * row[i] / total if total else 0
        print(f"  {names[i]:<12}" + " ".join(f"{v:>10}" for v in row)
              + f"   {pct:5.1f}% correct")

    # Point out signs that are often confused with each other.
    for i in range(n):
        for j in range(n):
            if i != j and cm[i].sum() and cm[i, j] / cm[i].sum() > 0.15:
                print(f"  ! '{display_name(class_names[i])}' is often "
                      f"mistaken for '{display_name(class_names[j])}' "
                      f"- collect more varied images of both.")


def backup_old_model():
    old = [p for p in (MODEL_PATH, LABELS_PATH) if os.path.exists(p)]
    if not old:
        return
    dest = os.path.join(MODEL_DIR, "old_model_backup_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(dest, exist_ok=True)
    for p in old:
        shutil.move(p, os.path.join(dest, os.path.basename(p)))
    print(f"\nOld model saved to: {dest}")


def save_model_and_labels(model, class_names):
    os.makedirs(MODEL_DIR, exist_ok=True)
    backup_old_model()
    model.save(MODEL_PATH)                       # .h5 -> Keras 2 format
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        for i, name in enumerate(class_names):
            f.write(f"{i} {display_name(name)}\n")
    print(f"Saved: {MODEL_PATH}\nSaved: {LABELS_PATH}")


def verify_saved_model(class_names, x_val):
    """Reload from disk the way cvzone does and make sure it predicts."""
    reloaded = tf.keras.models.load_model(MODEL_PATH)
    sample = (x_val[:1].astype(np.float32) / 127.0) - 1.0
    out = reloaded.predict(sample, verbose=0)
    assert out.shape == (1, len(class_names)), out.shape
    assert abs(float(out.sum()) - 1.0) < 1e-3
    print("Reload check passed: the saved model loads and predicts correctly.")


# =============================================================================
# MAIN
# =============================================================================

def main():
    class_names, x_train, y_train, x_val, y_val = load_dataset()
    print(f"\n{len(class_names)} signs | {len(x_train)} training images | "
          f"{len(x_val)} validation images")

    # Give rarer signs a bit more weight so a smaller folder isn't ignored.
    counts = np.bincount(y_train, minlength=len(class_names)).astype(float)
    weights = counts.sum() / (len(class_names) * counts)
    class_weights = {i: float(w) for i, w in enumerate(weights)}

    train_seq = BatchSequence(x_train, y_train, class_weights, augment=True)
    val_seq = BatchSequence(x_val, y_val, augment=False)

    model, base = build_model(len(class_names))

    # ---- Stage 1: train only the new output layer --------------------------
    print("\n=== Stage 1/2: training the classifier layer ===")
    compile_model(model, 1e-3)
    model.fit(train_seq, validation_data=val_seq, epochs=EPOCHS_HEAD,
              callbacks=[early_stop(4)], verbose=2)

    # ---- Stage 2: fine-tune the top of MobileNetV2 at a low learning rate --
    print("\n=== Stage 2/2: fine-tuning ===")
    base.trainable = True
    for layer in base.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in base.layers:                        # keep BatchNorm frozen
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 1e-5)
    model.fit(train_seq, validation_data=val_seq, epochs=EPOCHS_FINE,
              callbacks=[early_stop(3)], verbose=2)

    print_report(model, x_val, y_val, class_names)
    save_model_and_labels(model, class_names)
    verify_saved_model(class_names, x_val)

    print("\nDone! Now run:  python test.py")


if __name__ == "__main__":
    main()
