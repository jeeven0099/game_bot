# add_and_retrain.py
import os
import subprocess
import json
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score

# === USER SETTINGS ===
ffmpeg_path = r"C:\Users\user\Downloads\ffmpeg\ffmpeg-8.0-full_build\ffmpeg-8.0-full_build\bin\ffmpeg.exe"
video_path  = r"C:\Users\user\Downloads\football_highlights\city_vs_liverpool.mp4"   # the new video
work_dir    = r"C:\Users\user\Downloads\football_highlights\audio_baseline"
features_csv = os.path.join(work_dir, "features.csv")   # existing features CSV created during training
model_path   = os.path.join(work_dir, "rf_model_updated_1.joblib") 
new_model_path = os.path.join(work_dir, "rf_model_updated_4.joblib")

# Timestamps (these are positive goal+celebration intervals) - supply in seconds
# from your message:
goal_intervals = [
    (2470, 2475), 
    (4055, 4065),  
    (4505, 4510)   
]

# Extraction params
sr = 16000
n_mfcc = 20
clip_len = 5      # seconds for sampling negatives
neg_samples_per_video = len(goal_intervals) * 6  # how many negatives to sample (adjustable)

# temp directories
tmp_wav = os.path.join(work_dir, "tmp_full.wav")
tmp_dir = os.path.join(work_dir, "tmp_clips")
Path(tmp_dir).mkdir(parents=True, exist_ok=True)

# === HELPERS ===
def run_ffmpeg(cmd):
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

def video_to_wav(full_video, out_wav):
    if os.path.exists(out_wav):
        return
    cmd = [
        ffmpeg_path, "-y", "-i", full_video,
        "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", out_wav
    ]
    run_ffmpeg(cmd)

def extract_wav_segment(start_s, end_s, out_wav):
    """Extract segment (seconds) from tmp_wav into out_wav (wav)"""
    # Use ffmpeg with -ss and -to on the input file
    cmd = [
        ffmpeg_path, "-y", "-i", tmp_wav,
        "-ss", str(start_s), "-to", str(end_s),
        "-c:a", "pcm_s16le", out_wav
    ]
    run_ffmpeg(cmd)

def extract_features(wav_path, sr=sr, n_mfcc=n_mfcc):
    try:
        y, _ = librosa.load(wav_path, sr=sr, mono=True)
        if y.size == 0:
            return None
        rms = float(np.mean(librosa.feature.rms(y=y)))
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = float(librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0]) if onset_env.size else 0.0
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1).astype(np.float32)
        base = np.array([rms, centroid, bandwidth, flatness, zcr, tempo], dtype=np.float32)
        feats = np.concatenate([base, mfcc_mean], axis=0)
        if np.any(np.isnan(feats)) or np.any(np.isinf(feats)):
            return None
        return feats
    except Exception as e:
        print("Feature extraction error for", wav_path, e)
        return None

def video_duration_seconds(video_file):
    cmd = [ffmpeg_path, "-i", video_file]
    proc = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    stderr = proc.stderr
    for line in stderr.splitlines():
        if "Duration" in line:
            dur = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = dur.split(":")
            s, ms = s.split(".")
            return int(h)*3600 + int(m)*60 + int(s)
    raise RuntimeError("Cannot determine duration")

# === MAIN ===
print("1) Converting full video to WAV (once)...")
video_to_wav(video_path, tmp_wav)

total_dur = video_duration_seconds(video_path)
print(f"Video duration: {total_dur}s")

# === Generate positive example feature rows by slicing each goal interval into overlapping 5s clips ===
new_rows = []

print("2) Extracting positive (goal) clips and features...")
for idx, (s,e) in enumerate(goal_intervals):
    # create overlapping 5s clips every 2s inside the interval
    cur = s
    while cur + clip_len <= e:
        out_wav = os.path.join(tmp_dir, f"pos_{idx}_{cur}_{cur+clip_len}.wav")
        extract_wav_segment(cur, cur+clip_len, out_wav)
        feats = extract_features(out_wav)
        if feats is not None:
            new_rows.append({"features": feats, "label": 1, "src": out_wav, "start": cur, "end": cur+clip_len})
        cur += 2

# === Generate negative samples sampled uniformly from non-goal parts ===
print("3) Sampling negative clips from non-goal regions...")
# build non-goal intervals
non_goal_intervals = []
cursor = 0
sorted_goals = sorted(goal_intervals)
for (gs, ge) in sorted_goals:
    if cursor < gs:
        non_goal_intervals.append((cursor, gs))
    cursor = ge
if cursor < total_dur:
    non_goal_intervals.append((cursor, total_dur))

# sample negatives
neg_count = neg_samples_per_video
import random
attempts = 0
while len([r for r in new_rows if r["label"]==0]) < neg_count and attempts < neg_count*10:
    attempts += 1
    # pick a random non-goal interval
    if not non_goal_intervals:
        break
    a,b = random.choice(non_goal_intervals)
    if b - a < clip_len:
        continue
    start = random.randint(a, int(b - clip_len))
    out_wav = os.path.join(tmp_dir, f"neg_{start}_{start+clip_len}.wav")
    extract_wav_segment(start, start+clip_len, out_wav)
    feats = extract_features(out_wav)
    if feats is not None:
        new_rows.append({"features": feats, "label": 0, "src": out_wav, "start": start, "end": start+clip_len})

print(f"Collected {len([r for r in new_rows if r['label']==1])} positive and {len([r for r in new_rows if r['label']==0])} negative new samples.")

# === Load old features CSV if exists and append ===
if os.path.exists(features_csv):
    print("4) Loading existing features CSV and appending new rows...")
    df_old = pd.read_csv(features_csv)
    # original features columns are f0..f25
    feat_cols = [c for c in df_old.columns if c.startswith("f")]
    X_old = df_old[feat_cols].values
    y_old = df_old["label"].values
else:
    print("No existing features CSV found; creating new.")
    X_old = np.zeros((0, 6 + n_mfcc))
    y_old = np.zeros((0,), dtype=int)

# convert new_rows into matrix
X_new = np.vstack([r["features"] for r in new_rows])
y_new = np.array([r["label"] for r in new_rows], dtype=int)

# append
X_all = np.vstack([X_old, X_new]) if X_old.size else X_new
y_all = np.concatenate([y_old, y_new]) if X_old.size else y_new

# === Save combined features CSV ===
feat_cols = [f"f{i}" for i in range(X_all.shape[1])]
df_combined = pd.DataFrame(X_all, columns=feat_cols)
df_combined["label"] = y_all
# keep track of source where possible (for new rows attach mp4/wav)
src_col = []
if os.path.exists(features_csv):
    src_col = df_old.get("mp4_path", pd.Series([""]*len(df_old))).tolist()
else:
    src_col = [""] * len(X_all)
# For new rows, extend src_col
for r in new_rows:
    src_col.append(r.get("src", ""))
# trim/extend src_col to match rows
src_col = src_col[:len(df_combined)]
df_combined["mp4_path"] = src_col
df_combined.to_csv(features_csv, index=False)
print(f"Saved combined features CSV to {features_csv} (total samples: {len(df_combined)})")

# === Retrain model on combined data ===
print("5) Retraining model on combined dataset...")
X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)

clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42))
])
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:,1]
print(classification_report(y_test, y_pred, digits=3))
try:
    print("AUC:", roc_auc_score(y_test, y_prob))
except Exception:
    pass

# Save updated model
joblib.dump(clf, new_model_path)
print(f"Saved updated model to {new_model_path}")

print("Done.")
