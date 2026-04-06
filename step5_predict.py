"""
STEP 5 — Dyslexia Prediction
==============================
Eye Gaze-Based Dyslexia Detection

What this script does:
  1. Loads the trained Random Forest model (dyslexia_model.pkl)
  2. Loads the extracted features from the webcam session (extracted_features.pkl)
  3. Formats features to match the training data format
  4. Makes a prediction (Normal / Possible Dyslexia)
  5. Shows the result in the terminal AND on a visual OpenCV display window

Run AFTER step4_feature_extraction.py.

Libraries: pandas, scikit-learn, joblib, opencv-python
"""

import os
import pickle
import joblib
import pandas as pd
import numpy as np
import cv2

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE    = os.path.join(BASE_DIR, "dyslexia_model.pkl")
FEATURES_FILE = os.path.join(BASE_DIR, "feature_columns.pkl")
GAZE_FEATURES = os.path.join(BASE_DIR, "extracted_features.pkl")


def create_result_image(label, probability_dyslexic, features_dict):
    """
    Create an OpenCV display image showing the prediction result
    and key extracted features in a clean, readable layout.
    """
    # Canvas
    img = np.zeros((540, 760, 3), dtype=np.uint8)
    img[:] = (30, 30, 40)   # dark background

    is_dyslexic = (label == 1)

    # ── Header bar ─────────────────────────────────────────────
    header_color = (0, 70, 200) if is_dyslexic else (0, 150, 60)
    cv2.rectangle(img, (0, 0), (760, 80), header_color, -1)

    title = "Eye Gaze Dyslexia Detection"
    cv2.putText(img, title, (20, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # ── Result ─────────────────────────────────────────────────
    result_text = "⚠  POSSIBLE DYSLEXIA" if is_dyslexic else "✓  NORMAL"
    result_color = (0, 100, 255) if is_dyslexic else (0, 255, 120)
    cv2.putText(img, "RESULT:", (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 180, 180), 2)
    cv2.putText(img, result_text, (30, 185),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, result_color, 3)

    # ── Confidence bar ─────────────────────────────────────────
    prob_text = f"Dyslexia confidence: {probability_dyslexic * 100:.1f}%"
    cv2.putText(img, prob_text, (30, 235),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # Draw probability bar
    bar_x, bar_y = 30, 250
    bar_w, bar_h = 700, 22
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    fill_w = int(probability_dyslexic * bar_w)
    fill_color = (0, 100, 255) if is_dyslexic else (0, 200, 80)
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_color, -1)

    # Threshold line at 50%
    cv2.line(img, (bar_x + bar_w // 2, bar_y - 5),
             (bar_x + bar_w // 2, bar_y + bar_h + 5), (255, 255, 0), 2)
    cv2.putText(img, "50%", (bar_x + bar_w // 2 - 15, bar_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

    # ── Feature summary ────────────────────────────────────────
    cv2.putText(img, "Extracted Eye-Tracking Features:", (30, 305),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 220, 255), 2)

    feature_display = [
        ("Fixation count (n_fix)",         "n_fix_trial",                  "{:.0f}"),
        ("Total fixation duration (ms)",   "sum_fix_dur_trial",            "{:.0f}"),
        ("Mean fixation duration (ms)",    "mean_fix_dur_trial",           "{:.1f}"),
        ("Saccade count (n_sacc)",         "n_sacc_trial",                 "{:.0f}"),
        ("Mean saccade amplitude (px)",    "mean_sacc_ampl_trial",         "{:.1f}"),
        ("Total regressions",              "n_regress_trial",              "{:.0f}"),
        ("Regression ratio",              "ratio_progress_regress_trial",  "{:.3f}"),
        ("Within-line regressions",       "n_within_line_regress_trial",   "{:.0f}"),
        ("Between-line regressions",      "n_between_line_regress_trial",  "{:.0f}"),
    ]

    y_pos = 335
    for label_text, key, fmt in feature_display:
        val = features_dict.get(key, 0.0)
        line = f"  {label_text:<35s}: {fmt.format(val)}"
        cv2.putText(img, line, (30, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1)
        y_pos += 22

    # ── Footer ─────────────────────────────────────────────────
    cv2.rectangle(img, (0, 500), (760, 540), (45, 45, 55), -1)
    note = ("NOTE: This is a screening aid, not a clinical diagnosis."
            "  Press any key to close.")
    cv2.putText(img, note, (10, 526),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)

    return img


def main():
    print("=" * 60)
    print("STEP 5: Dyslexia Prediction")
    print("=" * 60)

    # ── Load model ─────────────────────────────────────────────
    if not os.path.exists(MODEL_FILE):
        print(f"[ERROR] Model file not found: {MODEL_FILE}")
        print("  Please run step2_model_training.py first.")
        return

    model = joblib.load(MODEL_FILE)
    feature_columns = joblib.load(FEATURES_FILE)
    print(f"\nModel loaded from : {MODEL_FILE}")
    print(f"Feature columns   : {feature_columns}")

    # ── Load extracted features ────────────────────────────────
    if not os.path.exists(GAZE_FEATURES):
        print(f"\n[ERROR] Feature file not found: {GAZE_FEATURES}")
        print("  Please run step3_realtime_gaze.py and step4_feature_extraction.py first.")
        return

    with open(GAZE_FEATURES, "rb") as f:
        feature_dict = pickle.load(f)

    print(f"\nExtracted features loaded:")
    for k, v in feature_dict.items():
        print(f"  {k:<35s}: {v:.3f}")

    # ── Build feature row in the correct column order ──────────
    row = {}
    for col in feature_columns:
        if col in feature_dict:
            row[col] = feature_dict[col]
        else:
            print(f"  [WARNING] Feature '{col}' not in extracted features — using 0.")
            row[col] = 0.0

    X_input = pd.DataFrame([row])[feature_columns]
    print(f"\nInput feature vector shape: {X_input.shape}")

    # ── Predict ────────────────────────────────────────────────
    # Convert to numpy to avoid sklearn feature-name warning
    X_arr = X_input.values
    pred_class = model.predict(X_arr)[0]          # 0 or 1
    pred_proba = model.predict_proba(X_arr)[0]    # [prob_class0, prob_class1]
    prob_dyslexic = pred_proba[1]

    # ── Terminal output ────────────────────────────────────────
    print("\n" + "═" * 55)
    print("  PREDICTION RESULT")
    print("═" * 55)

    if pred_class == 1:
        print("  ⚠  POSSIBLE DYSLEXIA DETECTED")
        print(f"     Confidence: {prob_dyslexic * 100:.1f}%")
        print("\n     Interpretation:")
        print("     The gaze pattern shows signs associated with dyslexia,")
        print("     such as high regressions, short fixations, or irregular")
        print("     saccade patterns. Please consult a specialist.")
    else:
        print("  ✓  READING PATTERN: NORMAL")
        print(f"     Confidence: {(1 - prob_dyslexic) * 100:.1f}% normal")
        print("\n     Interpretation:")
        print("     The gaze pattern shows typical reading behaviour.")
        print("     No strong indicators of dyslexia were detected.")

    print("═" * 55)
    print("\n  NOTE: This tool is for screening purposes only.")
    print("        It is NOT a substitute for a clinical diagnosis.\n")

    # ── Visual display ─────────────────────────────────────────
    result_img = create_result_image(pred_class, prob_dyslexic, feature_dict)
    cv2.imshow("Dyslexia Detection Result", result_img)
    print("Result window open. Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n✓ Step 5 complete. Pipeline finished!")


if __name__ == "__main__":
    main()
