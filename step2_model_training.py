"""
STEP 2 — Model Training
=========================
Eye Gaze-Based Dyslexia Detection using ETDD70 Dataset

What this script does:
  1. Loads the preprocessed dataset (processed_dataset.csv)
  2. Splits into training and testing sets (80% / 20%)
  3. Trains a Random Forest classifier
  4. Evaluates the model: accuracy, precision, recall, F1, confusion matrix
  5. Saves the trained model and feature column list using joblib

Run AFTER step1_dataset_preprocessing.py.

Libraries: pandas, scikit-learn, joblib, matplotlib (optional for plots)
Install if needed:
    pip install scikit-learn pandas joblib matplotlib
"""

import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import LabelEncoder

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "processed_dataset.csv")
MODEL_FILE = os.path.join(BASE_DIR, "dyslexia_model.pkl")
FEATURES_FILE = os.path.join(BASE_DIR, "feature_columns.pkl")

# The 9 features extracted in Step 1 — must match exactly
FEATURE_COLUMNS = [
    "n_fix_trial",
    "sum_fix_dur_trial",
    "mean_fix_dur_trial",
    "n_sacc_trial",
    "mean_sacc_ampl_trial",
    "n_regress_trial",
    "ratio_progress_regress_trial",
    "n_within_line_regress_trial",
    "n_between_line_regress_trial",
]

LABEL_COLUMN = "class_id"   # 0 = non-dyslexic, 1 = dyslexic
RANDOM_STATE = 42


def print_separator(title=""):
    print("\n" + "─" * 55)
    if title:
        print(f"  {title}")
    print("─" * 55)


def main():
    print("=" * 55)
    print("STEP 2: Model Training — Random Forest Classifier")
    print("=" * 55)

    # ── 1. Load dataset ─────────────────────────────────────────
    if not os.path.exists(INPUT_FILE):
        print(f"[ERROR] Input file not found: {INPUT_FILE}")
        print("  Please run step1_dataset_preprocessing.py first.")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"\nLoaded dataset: {df.shape[0]} subjects, {df.shape[1]} columns")
    print(f"Class distribution:\n{df['label'].value_counts().to_string()}\n")

    # ── 2. Prepare features and labels ─────────────────────────
    # Keep only feature columns that exist in the loaded data
    available_features = [c for c in FEATURE_COLUMNS if c in df.columns]
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        print(f"[WARNING] Missing feature columns: {missing}")

    X = df[available_features].values   # Feature matrix (shape: subjects × features)
    y = df[LABEL_COLUMN].values         # Labels: 0 or 1

    print(f"Feature matrix shape: {X.shape}")
    print(f"Labels: {y.tolist()}")

    # ── 3. Train / Test Split ───────────────────────────────────
    # stratify=y ensures both sets have similar class proportions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,          # 20% for testing
        random_state=RANDOM_STATE,
        stratify=y               # keeps class balance in both splits
    )
    print_separator("Train/Test Split")
    print(f"  Training samples : {len(X_train)}")
    print(f"  Testing  samples : {len(X_test)}")

    # ── 4. Train Random Forest ──────────────────────────────────
    print_separator("Training Random Forest")
    model = RandomForestClassifier(
        n_estimators=100,        # 100 decision trees in the forest
        max_depth=None,          # trees grow until all leaves are pure
        min_samples_split=2,     # minimum samples required to split a node
        random_state=RANDOM_STATE,
        class_weight="balanced"  # handles slight class imbalance if any
    )
    model.fit(X_train, y_train)
    print("  Model trained successfully!")

    # ── 5. Cross-Validation (using all data) ────────────────────
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"\n  5-Fold Cross-Validation Accuracy:")
    print(f"    Scores : {[round(s, 3) for s in cv_scores]}")
    print(f"    Mean   : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # ── 6. Evaluate on Test Set ─────────────────────────────────
    print_separator("Test Set Evaluation")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"  Accuracy  : {acc:.3f}  ({acc*100:.1f}%)")
    print(f"  Precision : {prec:.3f}")
    print(f"  Recall    : {rec:.3f}")
    print(f"  F1 Score  : {f1:.3f}")

    print("\n  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print("                 Predicted")
    print("              Non-Dys  Dyslexic")
    print(f"  Actual Non-Dys   {cm[0][0]:3d}      {cm[0][1]:3d}")
    print(f"  Actual Dyslexic  {cm[1][0]:3d}      {cm[1][1]:3d}")

    print("\n  Full Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Non-Dyslexic", "Dyslexic"]))

    # ── 7. Feature Importance ───────────────────────────────────
    print_separator("Feature Importances (Most Influential Features)")
    importances = model.feature_importances_
    feat_imp = sorted(zip(available_features, importances),
                      key=lambda x: x[1], reverse=True)
    for rank, (feature, imp) in enumerate(feat_imp, 1):
        bar = "█" * int(imp * 40)
        print(f"  {rank}. {feature:<35s} {imp:.4f} {bar}")

    # ── 8. Save Model and Feature List ──────────────────────────
    print_separator("Saving Model")
    joblib.dump(model, MODEL_FILE)
    joblib.dump(available_features, FEATURES_FILE)
    print(f"  Model saved      → {MODEL_FILE}")
    print(f"  Feature list saved → {FEATURES_FILE}")

    print("\n✓ Step 2 complete.")
    print("  You can now run the real-time pipeline:")
    print("    python step3_realtime_gaze.py      ← webcam gaze tracker (30s)")
    print("    python step4_feature_extraction.py  ← extract features from session")
    print("    python step5_predict.py             ← predict dyslexia")


if __name__ == "__main__":
    main()
