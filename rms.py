# rms_predict.py
import os
import subprocess
from pathlib import Path
import numpy as np
import librosa
import joblib
import pandas as pd

# === USER SETTINGS ===
ffmpeg_path = r"C:\Users\user\Downloads\ffmpeg\ffmpeg-8.0-full_build\ffmpeg-8.0-full_build\bin\ffmpeg.exe"
video_file = r"C:\Users\user\Downloads\football_highlights\liverpool_vs_totenham.mp4"
model_path = r"C:\Users\user\Downloads\football_highlights\audio_baseline\rf_model_updated_4.joblib"
output_csv = r"C:\Users\user\Downloads\football_highlights\audio_baseline\predicted_goals.csv"
sr = 16000  # sample rate
chunk_duration = 5  # seconds per chunk

# === FUNCTIONS ===
def mp4_to_wav(mp4_path, wav_path, sr=16000):
    if os.path.exists(wav_path):
        return
    cmd = [
        ffmpeg_path,
        "-y", "-i", mp4_path,
        "-ac", "1",
        "-ar", str(sr),
        wav_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

def extract_features(y, sr, n_mfcc=20):
    rms = float(np.mean(librosa.feature.rms(y=y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = float(librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0]) if onset_env.size else 0.0

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1).astype(np.float32)

    features = np.concatenate([[rms, centroid, bandwidth, flatness, zcr, tempo], mfcc_mean])
    return features, rms, centroid, zcr

# === PREPARE AUDIO ===
wav_file = Path(video_file).with_suffix(".wav")
mp4_to_wav(video_file, str(wav_file), sr=sr)

y, sr = librosa.load(str(wav_file), sr=sr, mono=True)
total_duration = librosa.get_duration(y=y, sr=sr)
num_chunks = int(np.ceil(total_duration / chunk_duration))

# === LOAD MODEL ===
model = joblib.load(model_path)

results = []

def seconds_to_hms(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02}:{m:02}:{s:02}"

for i in range(num_chunks):
    start_sample = int(i * chunk_duration * sr)
    end_sample = int(min((i + 1) * chunk_duration * sr, len(y)))
    y_chunk = y[start_sample:end_sample]

    if y_chunk.size == 0:
        continue

    features, rms, centroid, zcr = extract_features(y_chunk, sr)
    features = features.reshape(1, -1)
    prob = model.predict_proba(features)[0][1]

    start_s = i * chunk_duration
    end_s = min((i + 1) * chunk_duration, total_duration)

    results.append({
        "chunk_start": seconds_to_hms(start_s),
        "chunk_end": seconds_to_hms(end_s),
        "goal_prob": prob,
        "rms": rms,
        "spectral_centroid": centroid,
        "zero_crossing_rate": zcr
    })

# === SAVE RESULTS ===
df = pd.DataFrame(results)
df.to_csv(output_csv, index=False)
print(f"Saved predictions to {output_csv}")

# === LIKELY GOALS (threshold-based) ===
threshold = 0.4
likely_goals = df[df.goal_prob > threshold]
print("Likely goal timestamps:")
print(likely_goals)

# === MERGE CONSECUTIVE CHUNKS ===
merged_intervals = []
current_start = None
current_end = None
merge_gap = 15

# Helper to convert "HH:MM:SS" to seconds
def hms_to_seconds(hms: str) -> int:
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s

for _, row in likely_goals.iterrows():
    start_sec = hms_to_seconds(row["chunk_start"])
    end_sec = hms_to_seconds(row["chunk_end"])

    if current_start is None:
        current_start, current_end = start_sec, end_sec
    elif start_sec - current_end <= merge_gap:
        # Merge if within 15 seconds
        current_end = end_sec
    else:
        merged_intervals.append((current_start, current_end))
        current_start, current_end = start_sec, end_sec

if current_start is not None:
    merged_intervals.append((current_start, current_end))

# Convert merged intervals back to HH:MM:SS
print("\nMerged goal intervals (within 15s):")
for interval in merged_intervals:
    print(f"{seconds_to_hms(interval[0])} - {seconds_to_hms(interval[1])}")
