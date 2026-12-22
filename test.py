"""
Sign Language Detection - live test
===================================
Uses Model/keras_model.h5 + Model/labels.txt (exported from Teachable Machine).

Sign names are read from labels.txt, so after you retrain and replace the two
files in Model/, this script needs NO edits.

Press Q (or ESC) to quit.
"""

import math
import os

import cv2
import numpy as np
from cvzone.ClassificationModule import Classifier
from cvzone.HandTrackingModule import HandDetector

# ----------------------------- CONFIG ----------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Model", "keras_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "Model", "labels.txt")

CAMERA_INDEX = 0
OFFSET = 20
IMG_SIZE = 300
MAX_BAD_FRAMES = 30
# ------------------------------------------------------------------------------


def load_labels(path):
    """
    Read labels.txt. Teachable Machine writes lines like '0 Hello'; plain
    lines like 'Hello' also work. Returns a list in model-output order.
    """
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1])
            else:
                labels.append(line)
    return labels


def make_white_square(img_crop, bbox_w, bbox_h):
    """Same crop -> 300x300 white-background logic used in datacollection.py."""
    img_white = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255
    if img_crop is None or img_crop.size == 0 or bbox_w <= 0 or bbox_h <= 0:
        return img_white, False

    if bbox_h / bbox_w > 1:
        k = IMG_SIZE / bbox_h
        w_cal = math.ceil(k * bbox_w)
        if w_cal <= 0:
            return img_white, False
        img_resize = cv2.resize(img_crop, (w_cal, IMG_SIZE))
        h_r, w_r, _ = img_resize.shape
        w_gap = math.ceil((IMG_SIZE - w_r) / 2)
        if w_gap < 0 or w_gap + w_r > IMG_SIZE:
            return img_white, False
        img_white[:, w_gap:w_r + w_gap] = img_resize
    else:
        k = IMG_SIZE / bbox_w
        h_cal = math.ceil(k * bbox_h)
        if h_cal <= 0:
            return img_white, False
        img_resize = cv2.resize(img_crop, (IMG_SIZE, h_cal))
        h_r, w_r, _ = img_resize.shape
        h_gap = math.ceil((IMG_SIZE - h_r) / 2)
        if h_gap < 0 or h_gap + h_r > IMG_SIZE:
            return img_white, False
        img_white[h_gap:h_r + h_gap, :] = img_resize

    return img_white, True


def main():
    labels = load_labels(LABELS_PATH)
    print(f"Loaded {len(labels)} labels: {labels}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Could not open camera {CAMERA_INDEX}.")
        return

    detector = HandDetector(maxHands=1)
    classifier = Classifier(MODEL_PATH, LABELS_PATH)
    bad_frames = 0

    try:
        while True:
            success, img = cap.read()
            if not success or img is None or img.size == 0:
                bad_frames += 1
                if bad_frames >= MAX_BAD_FRAMES:
                    print("Camera stopped returning frames.")
                    break
                cv2.waitKey(10)
                continue
            bad_frames = 0

            img_output = img.copy()
            img_white = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255

            # findHands draws landmarks on img; the crop is taken from it,
            # exactly as in datacollection.py, so training and testing match.
            hands, img = detector.findHands(img)

            if hands:
                x, y, w, h = hands[0]['bbox']
                h_img, w_img = img.shape[:2]
                y1, y2 = max(0, y - OFFSET), min(h_img, y + h + OFFSET)
                x1, x2 = max(0, x - OFFSET), min(w_img, x + w + OFFSET)

                img_white, ok = make_white_square(img[y1:y2, x1:x2], w, h)

                if ok:
                    prediction, index = classifier.getPrediction(
                        img_white, draw=False)
                    confidence = float(prediction[index]) * 100
                    name = labels[index] if index < len(labels) else f"#{index}"
                    print(f"{name:<12} {confidence:5.1f}%  "
                          f"{[round(float(p), 2) for p in prediction]}")

                    cv2.rectangle(img_output, (x - OFFSET, y - OFFSET - 70),
                                  (x - OFFSET + 400, y - OFFSET - 10),
                                  (0, 255, 0), cv2.FILLED)
                    cv2.putText(img_output, f"{name} {confidence:.0f}%",
                                (x, y - 30), cv2.FONT_HERSHEY_COMPLEX, 1.5,
                                (0, 0, 0), 2)
                    cv2.rectangle(img_output, (x - OFFSET, y - OFFSET),
                                  (x + w + OFFSET, y + h + OFFSET),
                                  (0, 255, 0), 4)

            cv2.imshow('ImageWhite', img_white)
            cv2.imshow('Image', img_output)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()