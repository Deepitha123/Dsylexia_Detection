"""
STEP 1 — Dataset Preprocessing
================================
Eye Gaze-Based Dyslexia Detection using ETDD70 Dataset

What this script does:
  1. Loads all *_metrics.csv files from the data/data/ folder
  2. Extracts whole-trial eye-tracking features (one row per subject per task)
  3. Averages features across all 3 tasks → one row per subject
  4. Merges with dyslexia labels from dyslexia_class_label.csv
  5. Cleans and saves the final dataset to processed_dataset.csv

Libraries used: pandas, glob, os (all beginner-friendly, no installs needed beyond pandas)
"""

import os
import glob
import pandas as pd

# ──────────────────────────────────────────────
# CONFIGURATION — set your paths here
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # folder where this script lives
DATA_DIR = os.path.join(BASE_DIR, "data", "data")              # folder with all CSVs
LABEL_FILE = os.path.join(BASE_DIR, "dyslexia_class_label.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "processed_dataset.csv")

# These are the TRIAL-level feature columns we want from each metrics CSV.
# They appear on rows where aoi_kind is empty (whole trial summary row).
TRIAL_FEATURES = [
    "n_fix_trial",                   # Total number of fixations in the trial
    "sum_fix_dur_trial",             # Total duration of all fixations (ms)
    "mean_fix_dur_trial",            # Average duration per fixation (ms)
    "n_sacc_trial",                  # Total number of saccades
    "mean_sacc_ampl_trial",          # Average saccade amplitude (pixels/degrees)
    "n_regress_trial",               # Total regressions (backward eye movements)
    "ratio_progress_regress_trial",  # Ratio: regressions / (progressions + regressions)
    "n_within_line_regress_trial",   # Regressions within the same line
    "n_between_line_regress_trial",  # Regressions jumping to a previous line
]


def extract_subject_id(filepath):
    """
    Extract the numeric subject ID from a filename like:
    Subject_1003_T4_Meaningful_Text_metrics.csv → 1003
    """
    basename = os.path.basename(filepath)          # e.g. Subject_1003_T4_...
    parts = basename.split("_")                    # ['Subject', '1003', 'T4', ...]
    return int(parts[1])                           # → 1003


def load_trial_row(filepath):
    """
    Load one metrics CSV and return trial-level features.

    In ETDD70, the trial-level columns (n_fix_trial, n_sacc_trial, etc.)
    are REPEATED on every row of the file (they describe the whole trial,
    not just the current AOI row).  So we simply take the first row.
    """
    try:
        df = pd.read_csv(filepath)

        if df.empty:
            print(f"  [WARNING] Empty file: {os.path.basename(filepath)}")
            return None

        # Take the first row — trial-level columns are identical on all rows
        row = df.iloc[0]

        # Extract only the features we care about
        features = {col: row[col] for col in TRIAL_FEATURES if col in row.index}
        features["subject_id"] = extract_subject_id(filepath)
        return features

    except Exception as e:
        print(f"  [ERROR] Could not read {os.path.basename(filepath)}: {e}")
        return None


def main():
    print("=" * 60)
    print("STEP 1: Dataset Preprocessing")
    print("=" * 60)

    # ── 1. Find all metrics CSV files ──────────────────────────
    pattern = os.path.join(DATA_DIR, "*_metrics.csv")
    all_files = sorted(glob.glob(pattern))
    print(f"\nFound {len(all_files)} metrics CSV files in: {DATA_DIR}")

    if len(all_files) == 0:
        print("[ERROR] No files found. Check your DATA_DIR path.")
        return

    # ── 2. Extract trial-level features from each file ─────────
    print("\nExtracting trial-level features...")
    records = []
    for filepath in all_files:
        row = load_trial_row(filepath)
        if row is not None:
            records.append(row)

    print(f"  Extracted {len(records)} valid trial records.")

    # ── 3. Build DataFrame and average across tasks ─────────────
    # Each subject has 3 rows (3 tasks: Syllables, Meaningful Text, Pseudo Text).
    # We average all numeric features across those 3 rows → 1 row per subject.
    df = pd.DataFrame(records)
    print(f"\nRaw DataFrame shape (before aggregation): {df.shape}")
    print(f"Sample:\n{df.head(3).to_string()}\n")

    # Average features per subject across tasks
    feature_cols = [c for c in TRIAL_FEATURES if c in df.columns]
    df_agg = (
        df.groupby("subject_id")[feature_cols]
        .mean()
        .reset_index()
    )
    print(f"Aggregated shape (one row per subject): {df_agg.shape}")

    # ── 4. Load and merge labels ────────────────────────────────
    print(f"\nLoading labels from: {LABEL_FILE}")
    labels = pd.read_csv(LABEL_FILE)
    print(f"Label file shape: {labels.shape}")
    print(labels.head())

    # Rename 'subject_id' if needed (the label file uses 'subject_id')
    merged = df_agg.merge(labels[["subject_id", "class_id", "label"]],
                          on="subject_id", how="inner")
    print(f"\nMerged dataset shape: {merged.shape}")
    print(f"Class distribution:\n{merged['label'].value_counts()}\n")

    # ── 5. Data Cleaning ────────────────────────────────────────
    before = len(merged)
    merged.dropna(subset=feature_cols, inplace=True)
    after = len(merged)
    if before != after:
        print(f"[INFO] Dropped {before - after} rows with missing values.")

    # Check for any remaining NaN
    print(f"Missing values per column:\n{merged[feature_cols].isnull().sum()}\n")

    # ── 6. Save to CSV ──────────────────────────────────────────
    merged.to_csv(OUTPUT_FILE, index=False)
    print(f"[SUCCESS] Processed dataset saved to: {OUTPUT_FILE}")
    print(f"Final shape: {merged.shape}")
    print(f"\nFeature columns: {feature_cols}")
    print("\nFirst 3 rows:")
    print(merged.head(3).to_string())
    print("\n✓ Step 1 complete. Run step2_model_training.py next.")


if __name__ == "__main__":
    main()
