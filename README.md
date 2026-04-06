# 👁️ NeuroGaze — Eye Gaze-Based Dyslexia Detection

A computer vision system that detects dyslexia indicators by analysing real-time eye-tracking data from a standard webcam.  
The model is trained on the **ETDD70** clinical eye-tracking dataset and uses 9 oculomotor features (fixations, saccades, regressions) to classify reading patterns with a Random Forest classifier.

> ⚠️ **Disclaimer:** This tool is a screening aid for research and educational purposes only. It is **not** a substitute for a clinical diagnosis.

---

## ✨ Features

- 📹 **Real-time webcam gaze tracking** using OpenCV Haar Cascade classifiers (no GPU required)
- 🧠 **Random Forest classifier** trained on ETDD70 clinical dataset
- 📊 **9 oculomotor features** — fixations, saccades, within/between-line regressions
- 🌐 **Web dashboard** (`app.py`) for live tracking and `.pkl` file upload analysis
- 📂 **Modular 5-step pipeline** — easy to understand, extend, and reproduce

---

## 🗂️ Project Structure

```
Dyslexia_detection/
│
├── step1_dataset_preprocessing.py   # Load ETDD70 CSVs → processed_dataset.csv
├── step2_model_training.py          # Train Random Forest → dyslexia_model.pkl
├── step3_realtime_gaze.py           # Webcam gaze recording → gaze_session.pkl
├── step4_feature_extraction.py      # Extract features → extracted_features.pkl
├── step5_predict.py                 # Predict dyslexia (terminal + OpenCV window)
│
├── test_dyslexic_sample.py          # Quick sanity-check using a real dataset subject
├── app.py                           # FastAPI web server (NeuroGaze dashboard)
│
├── static/                          # Frontend UI files (HTML/CSS/JS)
├── data/data/                       # ETDD70 raw *_metrics.csv files (not tracked)
│
├── dyslexia_class_label.csv         # Subject ID → dyslexia label mapping
├── dyslexia_model.pkl               # Trained model (generated, not tracked by git)
├── feature_columns.pkl              # Feature column list (generated)
├── processed_dataset.csv            # Cleaned dataset (generated)
├── gaze_session.pkl                 # Webcam recording output (generated)
├── extracted_features.pkl           # Extracted gaze features (generated)
│
├── fixation_images/                 # Fixation heatmap assets
├── rois/                            # Region-of-interest masks
├── tasks_stimuli/                   # Reading task stimuli images
│
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

### Prerequisites

- Python 3.8+
- A working webcam (for Steps 3–5 and the web app)

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd Dyslexia_detection
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas scikit-learn joblib opencv-python numpy fastapi uvicorn python-multipart
```

### 4. Add the ETDD70 dataset

Place the ETDD70 `*_metrics.csv` files inside `data/data/`:

```
data/
└── data/
    ├── Subject_1001_T4_Meaningful_Text_metrics.csv
    ├── Subject_1001_T5_Syllables_metrics.csv
    ├── ...
```

> The dataset is not included in this repository. Download it from the official ETDD70 source.

---

## 🚀 Running the Pipeline

### Step 1 — Preprocess the Dataset

Loads all ETDD70 metrics CSVs, extracts 9 trial-level features per subject, averages across tasks, and merges with dyslexia labels.

```bash
python step1_dataset_preprocessing.py
```

**Output:** `processed_dataset.csv`

---

### Step 2 — Train the Model

Trains an 80/20 split Random Forest classifier with 5-fold cross-validation and prints accuracy, precision, recall, F1, and feature importances.

```bash
python step2_model_training.py
```

**Output:** `dyslexia_model.pkl`, `feature_columns.pkl`

---

### Step 3 — Real-Time Webcam Gaze Recording

Opens your webcam and records 30 seconds of eye-tracking data. Slowly look **LEFT ↔ RIGHT** to simulate reading.

```bash
python step3_realtime_gaze.py
```

- Press **`q`** to stop early
- **Output:** `gaze_session.pkl`

---

### Step 4 — Feature Extraction

Processes the recorded gaze session and computes the same 9 ETDD70-format features.

```bash
python step4_feature_extraction.py
```

**Output:** `extracted_features.pkl`

---

### Step 5 — Predict

Loads the trained model and extracted features, then displays the prediction in the terminal and as an OpenCV result window.

```bash
python step5_predict.py
```

**Output:** Terminal result + OpenCV window showing confidence bar and feature summary.

---

### (Optional) Sanity Check with a Real Dataset Subject

Tests the trained model against the first dyslexic subject from the processed dataset.

```bash
python test_dyslexic_sample.py
```

---

## 🌐 Web Dashboard

The `app.py` FastAPI server provides a browser-based interface for:

- **Live webcam gaze tracking** with real-time visualisation
- **`.pkl` file upload** — upload a `gaze_session.pkl` or `extracted_features.pkl` to analyse pre-recorded data

### Run the server

```bash
python app.py
```

Then open your browser at:

```
http://localhost:8000
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/video_feed` | MJPEG webcam stream |
| `POST` | `/api/start_recording` | Begin a 30-second gaze recording |
| `POST` | `/api/get_results` | Analyse recorded gaze and return prediction |
| `POST` | `/api/upload_pkl` | Upload a `.pkl` file for offline analysis |

---

## 🔬 Feature Reference

The system extracts these 9 oculomotor features, matching the ETDD70 dataset schema:

| Feature | Description |
|---------|-------------|
| `n_fix_trial` | Total number of fixation events |
| `sum_fix_dur_trial` | Total duration of all fixations (ms) |
| `mean_fix_dur_trial` | Average fixation duration (ms) |
| `n_sacc_trial` | Number of saccades (eye jumps between fixations) |
| `mean_sacc_ampl_trial` | Average saccade amplitude (pixels) |
| `n_regress_trial` | Total number of regressions (backward movements) |
| `ratio_progress_regress_trial` | Proportion of regressions vs. total movements |
| `n_within_line_regress_trial` | Small backward jumps (≤ 100 px) |
| `n_between_line_regress_trial` | Large backward jumps (> 100 px) |

---

## 📁 Files Generated (not tracked by git)

The following files are generated by the pipeline and excluded from version control via `.gitignore`:

| File | Generated By |
|------|-------------|
| `processed_dataset.csv` | `step1_dataset_preprocessing.py` |
| `dyslexia_model.pkl` | `step2_model_training.py` |
| `feature_columns.pkl` | `step2_model_training.py` |
| `gaze_session.pkl` | `step3_realtime_gaze.py` |
| `extracted_features.pkl` | `step4_feature_extraction.py` |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.8+ |
| Gaze Tracking | OpenCV (Haar Cascade) |
| ML Model | scikit-learn (Random Forest) |
| Dataset | ETDD70 Eye-Tracking Dataset |
| Web Server | FastAPI + Uvicorn |
| Frontend | HTML / CSS / JavaScript |

---

## 📄 License

This project is for academic and research use. Please cite the ETDD70 dataset appropriately when using this work.