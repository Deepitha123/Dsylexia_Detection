"""
STEP 4 — Feature Extraction from Gaze Session
===============================================
Eye Gaze-Based Dyslexia Detection

What this script does:
  Loads the saved gaze session (gaze_session.pkl) and computes
  the same 9 features that the ETDD70 dataset uses:

  Feature            | Description
  ──────────────────────────────────────────────────────
  n_fix_trial        | Total number of fixation events
  sum_fix_dur_trial  | Total duration of all fixations (ms)
  mean_fix_dur_trial | Average fixation duration (ms)
  n_sacc_trial       | Number of saccades (gaze shifts)
  mean_sacc_ampl_trial | Average pixel distance per saccade
  n_regress_trial    | Total backward gaze movements
  ratio_progress_reg | Proportion of regressions vs progressions
  n_within_line_reg  | Small backward jumps (≤ threshold pixels)
  n_between_line_reg | Large backward jumps (> threshold pixels)

  Saves results to extracted_features.pkl

Run AFTER step3_realtime_gaze.py.
"""

import os
import pickle
import math

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE  = os.path.join(BASE_DIR, "gaze_session.pkl")
OUTPUT_FILE = os.path.join(BASE_DIR, "extracted_features.pkl")

# Fixation detection parameters
FIXATION_VELOCITY_THRESHOLD = 30   # pixels/second: below this = fixation, above = saccade
FIXATION_MIN_DURATION_MS    = 100  # minimum duration (ms) to count as a fixation

# Regression classification
# If a backward jump is ≤ this many pixels, it's "within-line" (small regression)
# If it's larger, it's "between-line" (jumped to a previous line)
REGRESSION_THRESHOLD_PX = 100

# ──────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────

def pixel_distance(p1, p2):
    """Euclidean distance between two (x, y) points."""
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)


def detect_fixations(gaze_history):
    """
    Detect fixation events from raw gaze data using a simple velocity-based approach.

    A fixation is a period where the eye is relatively still (low velocity).
    We look at consecutive frames and group 'slow' frames into a fixation event.

    Returns a list of fixations:
        [{"duration_ms": float, "x": float, "y": float}, ...]
    """
    if len(gaze_history) < 2:
        return []

    fixations = []
    current_fixation_frames = [gaze_history[0]]   # start with first frame

    for i in range(1, len(gaze_history)):
        prev = gaze_history[i - 1]
        curr = gaze_history[i]

        # Time difference between frames (ms)
        dt_ms = curr["timestamp_ms"] - prev["timestamp_ms"]
        if dt_ms <= 0:
            dt_ms = 16.67   # assume ~60 FPS if timestamps are equal

        # Pixel distance moved
        dist_px = pixel_distance(
            (prev["iris_x"], prev["iris_y"]),
            (curr["iris_x"], curr["iris_y"])
        )

        # Speed in pixels per second
        speed_px_per_sec = dist_px / (dt_ms / 1000.0)

        if speed_px_per_sec <= FIXATION_VELOCITY_THRESHOLD:
            # Still → continue current fixation
            current_fixation_frames.append(curr)
        else:
            # Moving fast → end of fixation (if it lasted long enough)
            if len(current_fixation_frames) >= 2:
                duration_ms = (
                    current_fixation_frames[-1]["timestamp_ms"] -
                    current_fixation_frames[0]["timestamp_ms"]
                )
                if duration_ms >= FIXATION_MIN_DURATION_MS:
                    avg_x = sum(f["iris_x"] for f in current_fixation_frames) / len(current_fixation_frames)
                    avg_y = sum(f["iris_y"] for f in current_fixation_frames) / len(current_fixation_frames)
                    fixations.append({
                        "duration_ms": duration_ms,
                        "x": avg_x,
                        "y": avg_y,
                    })

            # Start a new fixation cluster
            current_fixation_frames = [curr]

    # Don't forget the last cluster
    if len(current_fixation_frames) >= 2:
        duration_ms = (
            current_fixation_frames[-1]["timestamp_ms"] -
            current_fixation_frames[0]["timestamp_ms"]
        )
        if duration_ms >= FIXATION_MIN_DURATION_MS:
            avg_x = sum(f["iris_x"] for f in current_fixation_frames) / len(current_fixation_frames)
            avg_y = sum(f["iris_y"] for f in current_fixation_frames) / len(current_fixation_frames)
            fixations.append({
                "duration_ms": duration_ms,
                "x": avg_x,
                "y": avg_y,
            })

    return fixations


def detect_saccades(fixations):
    """
    Detect saccadic movements between consecutive fixations.
    Each saccade is the jump from one fixation center to the next.

    Returns a list of saccade amplitudes (pixel distances).
    """
    saccades = []
    for i in range(1, len(fixations)):
        dist = pixel_distance(
            (fixations[i-1]["x"], fixations[i-1]["y"]),
            (fixations[i]["x"],   fixations[i]["y"])
        )
        saccades.append(dist)
    return saccades


def detect_regressions(fixations):
    """
    Detect regressions: backward (right-to-left) eye movements.

    For text reading, a forward progression is moving RIGHT on X axis.
    A regression is moving LEFT (the eye goes back to re-read something).

    Also classify into:
      - within-line: small X movement backward (|Δx| ≤ REGRESSION_THRESHOLD_PX)
      - between-line: large X movement backward (|Δx| > REGRESSION_THRESHOLD_PX)
    """
    n_regress = 0
    n_progress = 0
    n_within_line = 0
    n_between_line = 0

    for i in range(1, len(fixations)):
        dx = fixations[i]["x"] - fixations[i-1]["x"]   # positive = rightward = progressive

        if dx < 0:
            # Backward movement = regression
            n_regress += 1
            if abs(dx) <= REGRESSION_THRESHOLD_PX:
                n_within_line += 1   # small step back (within same line)
            else:
                n_between_line += 1  # large step back (back to previous line)
        else:
            n_progress += 1          # forward movement

    return n_regress, n_progress, n_within_line, n_between_line


def main():
    print("=" * 60)
    print("STEP 4: Feature Extraction from Gaze Session")
    print("=" * 60)

    # ── Load gaze session ──────────────────────────────────────
    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] Gaze session file not found: {INPUT_FILE}")
        print("  Please run step3_realtime_gaze.py first.")
        return

    with open(INPUT_FILE, "rb") as f:
        gaze_history = pickle.load(f)

    print(f"\nLoaded {len(gaze_history)} gaze data points from: {INPUT_FILE}")

    if len(gaze_history) < 10:
        print("[WARNING] Very few data points. Results may be unreliable.")
        print("  Consider re-running step3 with a longer recording.")

    # ── Detect fixations ───────────────────────────────────────
    print("\nDetecting fixations...")
    fixations = detect_fixations(gaze_history)
    print(f"  Found {len(fixations)} fixation events.")

    if len(fixations) == 0:
        print("[ERROR] No fixations detected. Cannot extract features.")
        print("  Check that your face was clearly visible during recording.")
        return

    # ── Detect saccades ────────────────────────────────────────
    saccades = detect_saccades(fixations)
    print(f"  Found {len(saccades)} saccades.")

    # ── Detect regressions ─────────────────────────────────────
    n_regress, n_progress, n_within_line, n_between_line = detect_regressions(fixations)
    print(f"  Progressions : {n_progress}")
    print(f"  Regressions  : {n_regress}  (within-line: {n_within_line}, between-line: {n_between_line})")

    # ── Compute final features (ETDD70 format) ─────────────────
    n_fix       = len(fixations)
    sum_fix_dur = sum(f["duration_ms"] for f in fixations)
    mean_fix_dur = sum_fix_dur / n_fix if n_fix > 0 else 0.0

    n_sacc        = len(saccades)
    mean_sacc_amp = sum(saccades) / n_sacc if n_sacc > 0 else 0.0

    total_movements = n_regress + n_progress
    ratio = n_regress / total_movements if total_movements > 0 else 0.0

    features = {
        "n_fix_trial":                   float(n_fix),
        "sum_fix_dur_trial":             float(sum_fix_dur),
        "mean_fix_dur_trial":            float(mean_fix_dur),
        "n_sacc_trial":                  float(n_sacc),
        "mean_sacc_ampl_trial":          float(mean_sacc_amp),
        "n_regress_trial":               float(n_regress),
        "ratio_progress_regress_trial":  float(ratio),
        "n_within_line_regress_trial":   float(n_within_line),
        "n_between_line_regress_trial":  float(n_between_line),
    }

    # ── Display extracted features ─────────────────────────────
    print("\n" + "─" * 55)
    print("  Extracted Features (ETDD70 format):")
    print("─" * 55)
    for k, v in features.items():
        print(f"  {k:<35s}: {v:.2f}")
    print("─" * 55)

    # ── Save features ─────────────────────────────────────────
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(features, f)

    print(f"\n[SUCCESS] Features saved to: {OUTPUT_FILE}")
    print("\n✓ Step 4 complete. Run step5_predict.py next.")


if __name__ == "__main__":
    main()
