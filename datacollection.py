"""
Sign Language Data Collection (multi-class)
===========================================
Captures hand images from your webcam, crops them around the detected hand,
places them on a 300x300 white background, and saves them into a per-sign
subfolder under  Data/.

Controls (click the video window first so it has keyboard focus):
    0-9   -> choose the active sign (folder) to record into
    N / P -> next / previous sign (useful if you have more than 10 signs)
    S     -> save the current white-background image
    Q/ESC -> quit

Requirements:  pip install opencv-python cvzone mediapipe numpy
"""

import math
import os
import time

import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# =============================================================================
# CONFIGURATION  (edit these to suit your project)
# =============================================================================

# Sign classes: each name becomes a folder inside Data/. Keys 0-9 select the
# first ten; use N/P to reach any beyond that.
# "nothing" is for NON-sign hand poses (relaxed hand, random gestures) so the
# model learns to say "Nothing" instead of forcing a wrong sign. Record it with
# your hand in view, since images can only be saved when a hand is detected.
CLASSES = ["hello", "i love you", "no", "okay", "please", "thank you", "yes",
           "nothing"]

CAMERA_INDEX = 0          # 0 = default webcam; try 1 if you have several
OFFSET = 20               # padding (px) around the hand bounding box
IMG_SIZE = 300            # saved images are IMG_SIZE x IMG_SIZE
MAX_BAD_FRAMES = 30       # consecutive failed camera reads before giving up
STATUS_SECONDS = 0.8      # how long on-screen status messages stay visible
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# Folder paths are built relative to THIS script, so it works on any machine
# (no hard-coded C:\Users\... path needed).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")

WINDOW_MAIN = "Image"


# Colors (BGR)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
YELLOW = (0, 255, 255)
BLACK = (0, 0, 0)


# =============================================================================
# FILE / FOLDER HELPERS
# =============================================================================

def display_name(folder_name):
    """'thank you' -> 'Thank you' (matches the names in labels.txt)."""
    return folder_name.capitalize()


def create_class_folders():
    """Create Data/<class> for every class if missing. Returns {class: path}."""
    folders = {}
    for name in CLASSES:
        path = os.path.join(DATA_DIR, name)
        os.makedirs(path, exist_ok=True)  # no error if it already exists
        folders[name] = path
    return folders


def count_images(folder):
    """Count image files already in a folder (so counts survive restarts)."""
    try:
        return sum(1 for f in os.listdir(folder)
                   if f.lower().endswith(IMAGE_EXTENSIONS))
    except OSError:
        return 0


def unique_image_path(folder):
    """Millisecond timestamp filename; never overwrites an existing file."""
    stamp = time.time_ns() // 1_000_000
    path = os.path.join(folder, f"Image_{stamp}.jpg")
    suffix = 0
    while os.path.exists(path):
        suffix += 1
        path = os.path.join(folder, f"Image_{stamp}_{suffix}.jpg")
    return path


def save_image(img, folder):
    """Write the image to disk. Returns the path on success, else None."""
    path = unique_image_path(folder)
    try:
        ok = cv2.imwrite(path, img)
    except cv2.error:
        ok = False
    return path if ok else None


# =============================================================================
# IMAGE PROCESSING  (same crop + white-background logic as your original)
# =============================================================================

def make_white_square(img_crop, bbox_w, bbox_h):
    """
    Fit the cropped hand onto an IMG_SIZE x IMG_SIZE white canvas, centered,
    preserving the original resize logic.

    Returns (image, ok). ok is False if the crop was empty/invalid, in which
    case the returned image is just a blank white canvas.
    """
    img_white = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255

    # Safeguards: empty crop or a zero-size box (avoids divide-by-zero).
    if img_crop is None or img_crop.size == 0 or bbox_w <= 0 or bbox_h <= 0:
        return img_white, False

    aspect_ratio = bbox_h / bbox_w

    if aspect_ratio > 1:
        # Tall hand: fit height to IMG_SIZE, center horizontally.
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
        # Wide hand: fit width to IMG_SIZE, center vertically.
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


# =============================================================================
# ON-SCREEN OVERLAY
# =============================================================================

def draw_overlay(canvas, active, counts, hand_found, status):
    """
    Draw the UI on `canvas` (a COPY of the frame, so nothing here ever ends
    up in the saved images).

    status: None or (text, color) shown briefly after save / errors.
    """
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    active_name = CLASSES[active]
    total = sum(counts.values())

    # --- Semi-transparent dark panels (drawn on a layer, then blended) ------
    layer = canvas.copy()
    cv2.rectangle(layer, (0, 0), (w, 72), BLACK, cv2.FILLED)            # top bar
    cv2.rectangle(layer, (0, h - 34), (w, h), BLACK, cv2.FILLED)        # bottom bar
    menu_h = 30 + 22 * len(CLASSES)
    cv2.rectangle(layer, (0, 80), (230, 80 + menu_h), BLACK, cv2.FILLED)  # menu
    cv2.addWeighted(layer, 0.6, canvas, 0.4, 0, canvas)

    # --- Top bar: active label, counts, hand status -------------------------
    cv2.putText(canvas, f"Recording: {display_name(active_name)}",
                (10, 30), font, 0.9, GREEN, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"Saved (this sign): {counts[active_name]}   "
                        f"Total: {total}",
                (10, 58), font, 0.6, WHITE, 1, cv2.LINE_AA)
    hand_text, hand_color = ("HAND OK", GREEN) if hand_found else ("NO HAND", RED)
    (tw, _), _ = cv2.getTextSize(hand_text, font, 0.7, 2)
    cv2.putText(canvas, hand_text, (w - tw - 10, 30),
                font, 0.7, hand_color, 2, cv2.LINE_AA)

    # --- Sign menu: shows every class, its key, and its saved count ---------
    cv2.putText(canvas, "SIGNS", (10, 100), font, 0.5, YELLOW, 1, cv2.LINE_AA)
    for i, name in enumerate(CLASSES):
        key_label = str(i) if i < 10 else "-"      # '-' = reach with N/P only
        is_active = (i == active)
        marker = ">" if is_active else " "
        line = f"{marker}[{key_label}] {display_name(name)} ({counts[name]})"
        cv2.putText(canvas, line, (10, 122 + 22 * i), font, 0.5,
                    GREEN if is_active else WHITE,
                    2 if is_active else 1, cv2.LINE_AA)

    # --- Bottom bar: key instructions ---------------------------------------
    cv2.putText(canvas, "0-9: select sign | N/P: next/prev | S: save | Q: quit",
                (10, h - 11), font, 0.5, WHITE, 1, cv2.LINE_AA)

    # --- Temporary status message (e.g. "Saved!") ---------------------------
    if status is not None:
        text, color = status
        (tw, th), _ = cv2.getTextSize(text, font, 0.9, 2)
        x = max(10, (w - tw) // 2)
        y = h - 55
        cv2.rectangle(canvas, (x - 8, y - th - 8), (x + tw + 8, y + 8),
                      BLACK, cv2.FILLED)
        cv2.putText(canvas, text, (x, y), font, 0.9, color, 2, cv2.LINE_AA)


# =============================================================================
# MAIN LOOP
# =============================================================================

def main():
    # 1) Make sure every Data/<class> folder exists.
    try:
        folders = create_class_folders()
    except OSError as e:
        print(f"Could not create data folders in '{DATA_DIR}': {e}")
        return None

    # 2) Start each sign's counter from what's already on disk.
    counts = {name: count_images(path) for name, path in folders.items()}

    # 3) Open the camera and check it actually worked.
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Could not open camera {CAMERA_INDEX}. Is it in use by another "
              f"app? Try changing CAMERA_INDEX.")
        return counts

    detector = HandDetector(maxHands=1)

    active = 0                  # index into CLASSES
    bad_frames = 0              # consecutive failed reads
    status = None               # (text, color) for the on-screen message
    status_until = 0.0
    window_opened = False

    print(f"Data folder: {DATA_DIR}")
    print(f"Recording into: {display_name(CLASSES[active])}  "
          f"(press 0-{min(len(CLASSES), 10) - 1} to switch, S to save, Q to quit)")

    try:
        while True:
            # ---- Read a frame, tolerating occasional camera hiccups --------
            success, img = cap.read()
            if not success or img is None or img.size == 0:
                bad_frames += 1
                if bad_frames >= MAX_BAD_FRAMES:
                    print("Camera stopped returning frames. Check the "
                          "connection and try again.")
                    break
                cv2.waitKey(10)
                continue
            bad_frames = 0

            # ---- Detect the hand -------------------------------------------
            # NOTE: findHands draws landmarks on `img`, and the crop below is
            # taken from it, exactly like your original code/test.py, so the
            # saved images match what your model sees at prediction time.
            hands, img = detector.findHands(img)

            img_white = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255
            hand_found = False
            bbox = None

            if hands:
                x, y, w, h = hands[0]['bbox']
                bbox = (x, y, w, h)

                # Clamp the crop box to the frame (no negative indexes).
                h_img, w_img = img.shape[:2]
                y1 = max(0, y - OFFSET)
                y2 = min(h_img, y + h + OFFSET)
                x1 = max(0, x - OFFSET)
                x2 = min(w_img, x + w + OFFSET)

                img_crop = img[y1:y2, x1:x2]
                img_white, hand_found = make_white_square(img_crop, w, h)

            # ---- Build the display frame (a copy: overlay never gets saved)
            img_output = img.copy()
            if bbox is not None:
                x, y, w, h = bbox
                cv2.rectangle(img_output, (x - OFFSET, y - OFFSET),
                              (x + w + OFFSET, y + h + OFFSET),
                              GREEN if hand_found else RED, 2)

            if status is not None and time.time() > status_until:
                status = None
            draw_overlay(img_output, active, counts, hand_found, status)

            cv2.imshow(WINDOW_WHITE, img_white)
            cv2.imshow(WINDOW_MAIN, img_output)
            window_opened = True

            # Stop cleanly if the user closes the window with the X button.
            try:
                if cv2.getWindowProperty(WINDOW_MAIN,
                                         cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

            # ---- Keyboard handling -----------------------------------------
            key = cv2.waitKey(1) & 0xFF

            if key == 255:                      # no key pressed
                continue

            if key in (ord('q'), ord('Q'), 27):  # Q or ESC
                break

            elif ord('0') <= key <= ord('9'):   # jump straight to a sign
                idx = key - ord('0')
                if idx < len(CLASSES):
                    active = idx
                    print(f"Switched to: {display_name(CLASSES[active])}")
                else:
                    status = (f"No sign assigned to key {idx}", YELLOW)
                    status_until = time.time() + STATUS_SECONDS

            elif key in (ord('n'), ord('N')):   # next sign
                active = (active + 1) % len(CLASSES)
                print(f"Switched to: {display_name(CLASSES[active])}")

            elif key in (ord('p'), ord('P')):   # previous sign
                active = (active - 1) % len(CLASSES)
                print(f"Switched to: {display_name(CLASSES[active])}")

            elif key in (ord('s'), ord('S')):   # save
                name = CLASSES[active]
                if not hand_found:
                    # Don't pollute the dataset with blank images.
                    status = ("No hand detected - not saved", RED)
                else:
                    path = save_image(img_white, folders[name])
                    if path:
                        counts[name] += 1
                        status = (f"Saved! ({counts[name]})", GREEN)
                        print(f"Saved: {path} "
                              f"({display_name(name)}: {counts[name]})")
                    else:
                        status = ("Save FAILED - check folder", RED)
                        print(f"Failed to write image into {folders[name]}")
                status_until = time.time() + STATUS_SECONDS

    finally:
        # Always release the camera and close windows, even on errors.
        cap.release()
        if window_opened:
            cv2.destroyAllWindows()

    print("\nFinal counts:")
    for name in CLASSES:
        print(f"  {display_name(name):<12} {counts[name]}")
    return counts


if __name__ == "__main__":
    main()
