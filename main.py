# main.py
import os
import whisper
import librosa
import numpy as np
from subprocess import run
import logging
import datetime
import matplotlib.pyplot as plt
import csv

# ---------- 0. Setup ----------
ffmpeg_dir = r"C:\Users\user\Downloads\ffmpeg\ffmpeg-8.0-full_build\ffmpeg-8.0-full_build\bin"
os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ["PATH"]
FFMPEG_PATH = os.path.join(ffmpeg_dir, "ffmpeg.exe")

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

# CSV log storage
csv_logs = []

def log_to_csv(event_type, start=None, end=None, text=None, keyword=None):
    csv_logs.append({
        "event_type": event_type,
        "start": format_time(start) if start is not None else "",
        "end": format_time(end) if end is not None else "",
        "keyword": keyword if keyword else "",
        "text": text if text else ""
    })

def save_csv(filename="logs.csv"):
    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["event_type", "start", "end", "keyword", "text"])
        writer.writeheader()
        writer.writerows(csv_logs)
    logging.info(f"Logs saved to {filename}")

# ---------- Utility: format seconds into HH:MM:SS ----------
def format_time(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))

# ---------- 1. Convert MKV to WAV ----------
def extract_audio(input_file, output_file="audio.wav"):
    run([FFMPEG_PATH, "-i", input_file, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", output_file, "-y"])
    logging.info(f"Extracted audio to {output_file}")
    return output_file

# ---------- Plot RMS ----------
def plot_crowd_and_keywords(audio_file, crowd_times, keyword_events, frame_length=2048, hop_length=512, top_percent=0.01):
    y, sr = librosa.load(audio_file)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    threshold = np.percentile(rms, 100 * (1 - top_percent))
    loud_mask = rms >= threshold

    plt.figure(figsize=(15, 5))
    plt.plot(times, rms, label='RMS Energy')
    plt.plot(times[loud_mask], rms[loud_mask], 'r.', label='Potential crowd spike')

    for start, end in crowd_times:
        plt.axvspan(start, end, color='orange', alpha=0.3, label='Sustained crowd spike')

    for evt in keyword_events:
        plt.axvline(evt['start'], color='green', linestyle='--', alpha=0.7)
        plt.text(evt['start'], threshold * 1.1, evt['keyword'], rotation=90, verticalalignment='bottom', color='green')

    plt.xlabel("Time (s)")
    plt.ylabel("RMS Energy")
    plt.title("Audio Loudness with Crowd Spikes and Keyword Events")
    plt.legend(loc='upper right')
    plt.show()

# ---------- 2. Detect loud moments ----------
def detect_crowd_spikes(audio_file, frame_length=2048, hop_length=512, top_percent=0.01, min_duration=1.0):
    y, sr = librosa.load(audio_file)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    threshold = np.percentile(rms, 100 * (1 - top_percent))
    loud_mask = rms >= threshold

    crowd_times = []
    in_spike = False
    start_time = None
    for i, is_loud in enumerate(loud_mask):
        if is_loud and not in_spike:
            in_spike = True
            start_time = times[i]
        elif not is_loud and in_spike:
            end_time = times[i]
            if (end_time - start_time) >= min_duration:
                crowd_times.append((float(start_time), float(end_time)))
            in_spike = False

    for start, end in crowd_times:
        logging.info(f"Crowd spike from {format_time(start)} to {format_time(end)}")
        log_to_csv("crowd_spike", start, end)

    logging.info(f"Detected {len(crowd_times)} sustained crowd spikes")
    return crowd_times

# ---------- 3. Transcribe with Whisper ----------
def transcribe_audio(audio_file, model_size="base"):
    model = whisper.load_model(model_size)
    result = model.transcribe(audio_file, word_timestamps=True)
    logging.info("Transcription done")
    return result

# ---------- 4. Detect keyword events ----------
def detect_keyword_events(transcription, keywords=["penalty", "red card", "yellow card", "save"]):
    events = []
    for segment in transcription['segments']:
        text = segment['text'].lower()
        for kw in keywords:
            if kw.lower() in text:
                evt = {
                    "keyword": kw,
                    "start": float(segment['start']),
                    "end": float(segment['end']),
                    "text": segment['text']
                }
                events.append(evt)

    for evt in events:
        logging.info(f"Keyword '{evt['keyword']}' from {format_time(evt['start'])} to {format_time(evt['end'])}: {evt['text']}")
        log_to_csv("keyword_event", evt['start'], evt['end'], evt['text'], evt['keyword'])

    logging.info(f"Detected {len(events)} keyword events")
    return events

# ---------- 5. Combine loudness + keywords ----------
def combine_events(crowd_times, keyword_events, tolerance=3.0):
    combined = []
    for evt in keyword_events:
        if any(start - tolerance <= evt['start'] <= end + tolerance for start, end in crowd_times):
            combined.append(evt)

    for evt in combined:
        logging.info(f"Highlight ({evt['keyword']}) at {format_time(evt['start'])}: {evt['text']}")
        log_to_csv("highlight", evt['start'], evt['end'], evt['text'], evt['keyword'])

    logging.info(f"Detected {len(combined)} potential highlight events combining crowd + keyword")
    return combined

# ---------- 6. Main ----------
if __name__ == "__main__":
    mkv_file = "che_vs_wesham.mkv"
    wav_file = extract_audio(mkv_file)

    crowd_spikes = detect_crowd_spikes(wav_file)
    transcription = transcribe_audio(wav_file, model_size="base")
    keyword_events = detect_keyword_events(transcription)
    highlight_events = combine_events(crowd_spikes, keyword_events)

    plot_crowd_and_keywords(wav_file, crowd_spikes, keyword_events)

    # Save all logs into CSV
    save_csv("logs.csv")
