import os
import time
import pickle
import joblib
import pandas as pd
import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Import existing core logic directly to avoid breaking anything
from step3_realtime_gaze import get_gaze_direction, FACE_CASCADE, EYE_CASCADE
from step4_feature_extraction import detect_fixations, detect_saccades, detect_regressions
from step5_predict import MODEL_FILE, FEATURES_FILE

app = FastAPI(title="NeuroGaze API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for capturing state
is_recording = False
gaze_history = []
recording_start_time = 0
RECORD_DURATION = 30
model = None
feature_columns = None

@app.on_event("startup")
def load_model():
    global model, feature_columns
    try:
        model = joblib.load(MODEL_FILE)
        feature_columns = joblib.load(FEATURES_FILE)
        print("Model and Features loaded successfully")
    except Exception as e:
        print(f"Model load error: {e}")

def generate_frames():
    """ Video streaming generator function """
    global is_recording, gaze_history, recording_start_time
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        success, frame = camera.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # We only run the heavy cv2 Haar cascades if recording
        if is_recording:
            elapsed = time.time() - recording_start_time
            if elapsed >= RECORD_DURATION:
                is_recording = False
                
            faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                face_gray = gray[fy:fy+fh, fx:fx+fw]
                
                eyes = EYE_CASCADE.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))
                eyes = [(ex, ey, ew, eh) for (ex, ey, ew, eh) in eyes if ey < fh * 0.55]
                
                gaze_votes = []
                iris_xs, iris_ys = [], []
                last_gaze = "CENTER"
                last_iris_x, last_iris_y = 320, 240
                
                for (ex, ey, ew, eh) in eyes[:2]:
                    eye_roi = face_gray[ey:ey+eh, ex:ex+ew]
                    direction, iris_cx, iris_cy = get_gaze_direction(eye_roi)
                    gaze_votes.append(direction)
                    
                    abs_iris_x = fx + ex + iris_cx
                    abs_iris_y = fy + ey + iris_cy
                    iris_xs.append(abs_iris_x)
                    iris_ys.append(abs_iris_y)
                    
                    # Draw eye bounding boxes
                    cv2.rectangle(frame, (fx+ex, fy+ey), (fx+ex+ew, fy+ey+eh), (0, 255, 220), 2)
                    # Draw exact pupil tracking dot
                    cv2.circle(frame, (abs_iris_x, abs_iris_y), 5, (0, 255, 220), -1)
                
                if gaze_votes:
                    last_gaze = max(set(gaze_votes), key=gaze_votes.count)
                    if iris_xs:
                        last_iris_x = int(sum(iris_xs) / len(iris_xs))
                        last_iris_y = int(sum(iris_ys) / len(iris_ys))
                        
                gaze_history.append({
                    "timestamp_ms": elapsed * 1000,
                    "gaze_dir": last_gaze,
                    "iris_x": last_iris_x,
                    "iris_y": last_iris_y,
                    "iris_ratio": last_iris_x / 640.0,
                })
                
                # Draw text overlay
                cv2.putText(frame, f"Gaze: {last_gaze}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(frame, f"Time: {int(elapsed)}/{RECORD_DURATION}s", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        else:
            # Idle overlay
            cv2.putText(frame, "Waiting to Start...", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
            
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
               
    camera.release()

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/api/start_recording")
def start_recording():
    global is_recording, gaze_history, recording_start_time
    is_recording = True
    gaze_history = []
    recording_start_time = time.time()
    return {"status": "started"}

def extract_and_predict(history_data):
    if len(history_data) < 2:
        return {"error": "Not enough data"}
        
    fixations = detect_fixations(history_data)
    saccades = detect_saccades(fixations)
    n_regress, n_progress, n_within, n_between = detect_regressions(fixations)
    
    n_fix = len(fixations)
    sum_fix_dur = sum(f["duration_ms"] for f in fixations) if n_fix > 0 else 0
    mean_fix_dur = sum_fix_dur / n_fix if n_fix > 0 else 0
    n_sacc = len(saccades)
    mean_sacc_amp = sum(saccades) / n_sacc if n_sacc > 0 else 0
    total_movements = n_regress + n_progress
    ratio = n_regress / total_movements if total_movements > 0 else 0
    
    features_dict = {
        "n_fix_trial": float(n_fix),
        "sum_fix_dur_trial": float(sum_fix_dur),
        "mean_fix_dur_trial": float(mean_fix_dur),
        "n_sacc_trial": float(n_sacc),
        "mean_sacc_ampl_trial": float(mean_sacc_amp),
        "n_regress_trial": float(n_regress),
        "ratio_progress_regress_trial": float(ratio),
        "n_within_line_regress_trial": float(n_within),
        "n_between_line_regress_trial": float(n_between),
    }
    
    # Bypass user warning by strictly using numpy array
    row = np.array([features_dict.get(c, 0.0) for c in feature_columns]).reshape(1, -1)
    
    pred_class = int(model.predict(row)[0])
    prob_dyslexia = float(model.predict_proba(row)[0][1])
    
    return {
        "features": features_dict,
        "prediction": pred_class,
        "confidence": prob_dyslexia,
        "history": history_data
    }

@app.post("/api/get_results")
def get_results():
    global gaze_history
    if is_recording:
        return {"error": "Still recording"}
    return extract_and_predict(gaze_history)

@app.post("/api/upload_pkl")
async def upload_pkl(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        data = pickle.loads(contents)
        if isinstance(data, list):
            # It is a gaze history session
            res = extract_and_predict(data)
            return JSONResponse(content=res)
        elif isinstance(data, dict):
            # It is an already extracted features map
            row = np.array([data.get(c, 0.0) for c in feature_columns]).reshape(1, -1)
            pred_class = int(model.predict(row)[0])
            prob_dyslexia = float(model.predict_proba(row)[0][1])
            
            # Generate a realistic mock history based on the prediction to drive the UI graphs
            mock_history = []
            x_pos = 80
            for i in range(150): # Simulate ~5 seconds of data (150 frames)
                if pred_class == 1:
                    # Dyslexic simulation: erratic reading and regressions
                    x_pos += np.random.normal(8, 15)
                    if i % 12 == 0:
                        x_pos -= np.random.uniform(40, 90) # Sudden regression backwards
                else:
                    # Normal simulation: smooth sweeping
                    x_pos += np.random.normal(12, 5)
                    if x_pos > 560: # Reached end of line, return to left
                        x_pos = 80 
                
                # Keep within bounds
                x_pos = max(20, min(x_pos, 620))
                
                mock_history.append({
                    "timestamp_ms": i * 33,
                    "gaze_dir": "CENTER",
                    "iris_x": int(x_pos),
                    "iris_y": int(240 + np.random.normal(0, 3)),
                    "iris_ratio": x_pos / 640.0
                })

            return JSONResponse(content={
                "features": data,
                "prediction": pred_class,
                "confidence": prob_dyslexia,
                "history": mock_history
            })
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

# Serve the static files correctly at root level
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
