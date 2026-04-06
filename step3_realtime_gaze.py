"""
STEP 3 — Real-Time Gaze Tracker (Webcam)
==========================================
Eye Gaze-Based Dyslexia Detection using OpenCV

NOTE: This version uses OpenCV's built-in Haar cascade classifiers
      to detect eyes and estimate gaze direction — no extra model
      downloads needed. Works with mediapipe >= 0.10 or without it.

What this script does:
  1. Opens your webcam using OpenCV
  2. Detects face and eyes using Haar cascade classifiers (built into OpenCV)
  3. Estimates gaze direction: LEFT / CENTER / RIGHT from eye-region brightness
  4. Records gaze data for 30 seconds
  5. Saves gaze_session.pkl for feature extraction

Controls:
  Press 'q' to quit early
  Session auto-stops after RECORD_DURATION seconds
"""

import os
import time
import pickle
import cv2
import numpy as np

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(BASE_DIR, "gaze_session.pkl")

RECORD_DURATION = 30        # seconds to record
WEBCAM_INDEX    = 0         # 0 = laptop built-in camera

# ──────────────────────────────────────────────
# HAAR CASCADE PATHS (bundled with OpenCV)
# ──────────────────────────────────────────────
CASCADE_BASE = cv2.data.haarcascades   # built-in OpenCV data folder

FACE_CASCADE = cv2.CascadeClassifier(
    os.path.join(CASCADE_BASE, "haarcascade_frontalface_default.xml")
)
EYE_CASCADE = cv2.CascadeClassifier(
    os.path.join(CASCADE_BASE, "haarcascade_eye.xml")
)


def get_gaze_direction(eye_roi_gray):
    """
    Estimate gaze direction from a grayscale crop of one eye region.

    Approach:
      - Threshold the eye ROI to find the darkest blob (the pupil/iris is darker
        than the sclera/white of the eye).
      - Find the centroid of the dark region.
      - Compare its horizontal position to the eye ROI width:
          left third  → gaze LEFT
          right third → gaze RIGHT
          middle      → CENTER

    Returns: ('LEFT' | 'CENTER' | 'RIGHT', iris_cx_in_roi, iris_cy_in_roi)
    """
    h, w = eye_roi_gray.shape
    if h < 5 or w < 5:
        return "CENTER", w // 2, h // 2

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(eye_roi_gray, (7, 7), 0)

    # Threshold: keep only the darkest pixels (pupil/iris area)
    _, thresh = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)

    # Find contours of dark regions
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Take the largest dark contour = most likely the pupil
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = w // 2, h // 2
    else:
        cx, cy = w // 2, h // 2

    # Decide direction based on horizontal position within the eye
    left_boundary  = w * 0.35
    right_boundary = w * 0.65

    if cx < left_boundary:
        direction = "LEFT"
    elif cx > right_boundary:
        direction = "RIGHT"
    else:
        direction = "CENTER"

    return direction, cx, cy


def draw_overlay(frame, gaze_dir, eye_rects, elapsed, total):
    """Draw gaze annotation, eye boxes, and timer on the frame."""
    h, w = frame.shape[:2]

    color_map = {
        "LEFT":   (0, 200, 255),   # orange
        "RIGHT":  (255, 100, 0),   # blue
        "CENTER": (0, 230, 0),     # green
    }
    text_color = color_map.get(gaze_dir, (255, 255, 255))

    # Draw detected eye rectangles
    for (ex, ey, ew, eh) in eye_rects:
        cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), (0, 255, 220), 2)

    # Gaze direction label
    cv2.putText(frame, f"Gaze: {gaze_dir}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, text_color, 3)

    # Timer bar
    remaining = max(0, total - elapsed)
    cv2.putText(frame, f"Recording: {remaining:.1f}s left", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

    # Progress bar
    bar_w = int((elapsed / total) * (w - 40))
    cv2.rectangle(frame, (20, 110), (w - 20, 125), (60, 60, 60), -1)
    cv2.rectangle(frame, (20, 110), (20 + bar_w, 125), (0, 200, 100), -1)

    # Instructions
    cv2.putText(frame, "Look LEFT <--> RIGHT slowly, like reading.", (20, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.putText(frame, "Press 'q' to stop early.", (20, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    return frame


def main():
    print("=" * 60)
    print("STEP 3: Real-Time Gaze Tracker (OpenCV Haar Cascade)")
    print("=" * 60)
    print(f"\nRecording duration : {RECORD_DURATION} seconds")
    print("When the window opens:")
    print("  → Slowly look LEFT, then RIGHT, then LEFT, then RIGHT...")
    print("  → Simulate reading a line of text.\n")

    # Verify cascades loaded OK
    if FACE_CASCADE.empty():
        print("[ERROR] Face cascade failed to load.")
        print("  Your OpenCV installation may be missing data files.")
        return
    if EYE_CASCADE.empty():
        print("[ERROR] Eye cascade failed to load.")
        return
    print("Haar cascades loaded OK.")

    # ── Open Webcam ────────────────────────────────────────────
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Could not open webcam (index {WEBCAM_INDEX}).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    gaze_history = []
    start_time   = time.time()
    last_gaze    = "CENTER"
    last_iris_x  = 320
    last_iris_y  = 240

    print("Recording started. Press 'q' to stop early.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame.")
            break

        elapsed = time.time() - start_time
        if elapsed >= RECORD_DURATION:
            print(f"Recording complete ({RECORD_DURATION}s).")
            break

        # Flip for mirror view
        frame = cv2.flip(frame, 1)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Detect face ───────────────────────────────────────
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        eye_rects_abs = []   # for drawing

        if len(faces) > 0:
            # Use the largest face detected
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            face_gray = gray[fy:fy + fh, fx:fx + fw]
            face_color = frame[fy:fy + fh, fx:fx + fw]

            # ── Detect eyes within face region ────────────────
            eyes = EYE_CASCADE.detectMultiScale(
                face_gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20)
            )

            # Keep only the top half of the face (filter out nose/mouth false positives)
            eyes = [(ex, ey, ew, eh) for (ex, ey, ew, eh) in eyes if ey < fh * 0.55]

            gaze_votes = []
            iris_xs, iris_ys = [], []

            for (ex, ey, ew, eh) in eyes[:2]:   # at most 2 eyes
                eye_roi = face_gray[ey:ey + eh, ex:ex + ew]
                direction, iris_cx, iris_cy = get_gaze_direction(eye_roi)
                gaze_votes.append(direction)

                # Convert iris position back to full-frame coordinates
                abs_iris_x = fx + ex + iris_cx
                abs_iris_y = fy + ey + iris_cy
                iris_xs.append(abs_iris_x)
                iris_ys.append(abs_iris_y)

                # For drawing
                eye_rects_abs.append((fx + ex, fy + ey, ew, eh))
                cv2.circle(frame, (abs_iris_x, abs_iris_y), 5, (0, 255, 220), -1)

            # Majority vote on gaze direction
            if gaze_votes:
                last_gaze = max(set(gaze_votes), key=gaze_votes.count)
                if iris_xs:
                    last_iris_x = int(sum(iris_xs) / len(iris_xs))
                    last_iris_y = int(sum(iris_ys) / len(iris_ys))

        # Record gaze data point
        timestamp_ms = elapsed * 1000
        gaze_history.append({
            "timestamp_ms": timestamp_ms,
            "gaze_dir":     last_gaze,
            "iris_x":       last_iris_x,
            "iris_y":       last_iris_y,
            "iris_ratio":   last_iris_x / 640.0,   # normalized 0-1
        })

        # Draw overlay
        frame = draw_overlay(frame, last_gaze, eye_rects_abs, elapsed, RECORD_DURATION)
        cv2.imshow("Gaze Tracker — Dyslexia Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Early stop.")
            break

    # ── Cleanup ────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    # ── Save ───────────────────────────────────────────────────
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(gaze_history, f)

    print(f"\nGaze session saved: {len(gaze_history)} data points → {OUTPUT_FILE}")

    if gaze_history:
        directions = [g["gaze_dir"] for g in gaze_history]
        print("\nGaze direction counts:")
        for d in ["LEFT", "CENTER", "RIGHT"]:
            c = directions.count(d)
            print(f"  {d:8s}: {c:4d} frames ({100*c/len(directions):.1f}%)")

    print("\n✓ Step 3 complete. Run step4_feature_extraction.py next.")


if __name__ == "__main__":
    main()
