import os
import subprocess
from pathlib import Path
import random
import ffmpeg
import subprocess
import json
# ===== PARAMETERS =====
input_file = "por_vs_spain.mp4"
output_dir = "clips"
clip_length = 5   # seconds per clip
stride = 2        # seconds between consecutive clips
ffmpeg_path = r"C:\Users\user\Downloads\ffmpeg\ffmpeg-8.0-full_build\ffmpeg-8.0-full_build\bin\ffmpeg.exe"

# Goal + celebration timestamps (start, end) in seconds
goal_segments = [
    (5*60+55, 6*60+20),
    (25*60+30, 25*60+55),
    (46*60+5, 46*60+35),
    (58*60+20, 58*60+40),
    (1*60*60+1*60+40, 1*60*60+2*60+3),
    (1*60*60+31*60+20, 1*60*60+31*60+48)
]

# Create output folders
Path(output_dir).mkdir(exist_ok=True)
goal_dir = os.path.join(output_dir, "goal")
no_goal_dir = os.path.join(output_dir, "no_goal")
Path(goal_dir).mkdir(exist_ok=True)
Path(no_goal_dir).mkdir(exist_ok=True)

# ===== FUNCTION TO EXTRACT CLIPS =====
def extract_clip(start, end, output_path):
    subprocess.run([
        ffmpeg_path, "-y", "-i", input_file,
        "-ss", str(start),
        "-to", str(end),
        "-c", "copy",
        output_path
    ])

# ===== GENERATE GOAL CLIPS =====
clip_id = 0
for start_sec, end_sec in goal_segments:
    current = start_sec
    while current + clip_length <= end_sec:
        output_path = os.path.join(goal_dir, f"clip_{clip_id:03d}.mp4")
        extract_clip(current, current + clip_length, output_path)
        clip_id += 1
        current += stride

print(f"Generated {clip_id} goal clips.")


ffmpeg_dir = r"C:\Users\user\Downloads\ffmpeg\ffmpeg-8.0-full_build\ffmpeg-8.0-full_build\bin"
ffprobe_path = os.path.join(ffmpeg_dir, "ffprobe.exe")

def get_duration(video_path):
    """Return duration of video in seconds using ffprobe."""
    result = subprocess.run([
        ffprobe_path,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        video_path
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    info = json.loads(result.stdout)
    return float(info["format"]["duration"])

# Usage
duration = get_duration(input_file)
print(f"Video duration: {duration:.2f} seconds")
# ===== GENERATE NO-GOAL CLIPS =====
clip_id = 0
current = 0
no_goal_stride = 5  # you can also randomize
no_goal_clips = []

while current + clip_length <= duration:
    # Check if this clip overlaps any goal segment
    overlaps = any((current < end and current + clip_length > start) for start, end in goal_segments)
    
    if not overlaps:
        output_path = os.path.join(no_goal_dir, f"clip_{clip_id:03d}.mp4")
        extract_clip(current, current + clip_length, output_path)
        no_goal_clips.append(output_path)
        clip_id += 1
    
    current += no_goal_stride

print(f"Generated {clip_id} no-goal clips.")
