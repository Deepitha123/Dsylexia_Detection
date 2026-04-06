
import pandas as pd
import joblib

# Load Model
model = joblib.load("dyslexia_model.pkl")
features = joblib.load("feature_columns.pkl")

# Load Dataset
df = pd.read_csv("processed_dataset.csv")

# Grab the first Dyslexic subject (Class 1)
patient = df[df["label"] == "dyslexic"].iloc[0]

print("=======================================================")
print(f"Testing real patient data: Subject {patient['subject_id']}")
print("=======================================================\n")

# Extract the features for prediction
X = pd.DataFrame([patient])[features].values

# Predict
pred_class = model.predict(X)[0]
prob = model.predict_proba(X)[0][1]

if pred_class == 1:
    print(f"⚠  POSSIBLE DYSLEXIA DETECTED (Confidence: {prob*100:.1f}%)")
else:
    print(f"✓  NORMAL (Confidence: {(1-prob)*100:.1f}%)")
