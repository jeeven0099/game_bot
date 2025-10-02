# train_goal_audio_baseline.py
import os
import subprocess
import json
from pathlib import Path
import numpy as np
import librosa
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# === USER SETTINGS ===
ffmpeg_path = r"C:\Users\user\Downloads\ffmpeg\ffmpeg-8.0-full_build\ffmpeg-8.0-full_build\bin\ffmpeg.exe"

# Point these to your folders of mp4 clips
goal_mp4_dir    = r"C:\Users\user\Downloads\football_highlights\clips\goal"
no_goal_mp4_dir = r"C:\Users\user\Downloads\football_highlights\clips\no_goal"

# Output artifacts
work_dir = r"C:\Users\user\Downloads\football_highlights\audio_baseline"
Path(work_dir).mkdir(parents=True, exist_ok=True)
wav_goal_dir = os.path.join(work_dir, "wav_goal")
wav_nogoal_dir = os.path.join(work_dir, "wav_no_goal")
Path(wav_goal_dir).mkdir(exist_ok=True)
Path(wav_nogoal_dir).mkdir(exist_ok=True)

features_csv = os.path.join(work_dir, "features.csv")
model_path   = os.path.join(work_dir, "rf_model.joblib")
pred_csv     = os.path.join(work_dir, "predictions.csv")

# === AUDIO EXTRACTION (FFMPEG) ===
def mp4_to_wav(mp4_path: str, wav_path: str, sr: int = 16000):
    """Extract mono WAV at sr Hz using ffmpeg."""
    if os.path.exists(wav_path):
        return
    cmd = [
        ffmpeg_path,
        "-y", "-i", mp4_path,
        "-ac", "1",        # mono
        "-ar", str(sr),    # sample rate
        wav_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

# === FEATURE EXTRACTION (LIBROSA) ===
def extract_features(wav_path: str, sr: int = 16000, n_mfcc: int = 20):
    """
    Returns a 1D numpy array of audio features.
    Includes: RMS, spectral centroid, bandwidth, flatness, ZCR, tempo, and MFCC means.
    """
    try:
        y, sr = librosa.load(wav_path, sr=sr, mono=True)
        if y.size == 0:
            return None

        # short-time features (mean-pooled)
        rms = float(np.mean(librosa.feature.rms(y=y)))
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

        # tempo via onset envelope (more stable than direct beat on short/noisy clips)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = float(librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0]) if onset_env.size else 0.0

        # MFCCs (mean across time)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1).astype(np.float32)  # shape (n_mfcc,)

        base_feats = np.array([rms, centroid, bandwidth, flatness, zcr, tempo], dtype=np.float32)
        feats = np.concatenate([base_feats, mfcc_mean], axis=0)  # length = 6 + n_mfcc
        if np.any(np.isnan(feats)) or np.any(np.isinf(feats)):
            return None
        return feats
    except Exception:
        return None

# === COLLECT DATA ===
def collect_pairs(mp4_dir: str, wav_out_dir: str, label: int):
    rows = []
    for name in os.listdir(mp4_dir):
        if not name.lower().endswith(".mp4"):
            continue
        mp4_path = os.path.join(mp4_dir, name)
        wav_name = os.path.splitext(name)[0] + ".wav"
        wav_path = os.path.join(wav_out_dir, wav_name)
        mp4_to_wav(mp4_path, wav_path)

        feats = extract_features(wav_path)
        if feats is None:
            # Skip problematic files
            continue

        rows.append({
            "mp4_path": mp4_path,
            "wav_path": wav_path,
            "label": label,
            # Store features as list; expand later
            "features": feats
        })
    return rows

print("Extracting features from GOAL clips...")
goal_rows = collect_pairs(goal_mp4_dir, wav_goal_dir, label=1)

print("Extracting features from NO-GOAL clips...")
nogoal_rows = collect_pairs(no_goal_mp4_dir, wav_nogoal_dir, label=0)

all_rows = goal_rows + nogoal_rows
if not all_rows:
    raise RuntimeError("No clips found. Check your goal/no_goal directories.")

# Build feature matrix and labels
feat_mat = np.vstack([r["features"] for r in all_rows])  # (N, D)
labels = np.array([r["label"] for r in all_rows], dtype=np.int32)

# Save a tidy features CSV (for inspection)
feat_cols = [f"f{i}" for i in range(feat_mat.shape[1])]
df = pd.DataFrame(feat_mat, columns=feat_cols)
df["label"] = labels
df["mp4_path"] = [r["mp4_path"] for r in all_rows]
df["wav_path"] = [r["wav_path"] for r in all_rows]
df.to_csv(features_csv, index=False)
print(f"Saved features to {features_csv}")

# === TRAIN / EVAL ===
X_train, X_test, y_train, y_test = train_test_split(
    feat_mat, labels, test_size=0.2, random_state=42, stratify=labels
)

# RandomForest doesn’t strictly need scaling, but we’ll include it for safety/consistency
clf = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=42
    ))
])

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Probability for AUC
if hasattr(clf.named_steps["rf"], "predict_proba"):
    y_prob = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
else:
    y_prob = None
    auc = None

print("\n=== Evaluation ===")
print(classification_report(y_test, y_pred, digits=3))
if auc is not None:
    print(f"AUC: {auc:.3f}")

# Save model
joblib.dump(clf, model_path)
print(f"\nSaved model to {model_path}")

# Save per-clip predictions on the whole set (useful to inspect)
if hasattr(clf.named_steps["rf"], "predict_proba"):
    probs_all = clf.predict_proba(feat_mat)[:, 1]
else:
    # Fallback: use predicted labels as pseudo-prob
    probs_all = clf.predict(feat_mat).astype(float)

pred_df = pd.DataFrame({
    "mp4_path": [r["mp4_path"] for r in all_rows],
    "label": labels,
    "pred_prob_goal": probs_all
})
pred_df.to_csv(pred_csv, index=False)
print(f"Saved per-clip predictions to {pred_csv}")
