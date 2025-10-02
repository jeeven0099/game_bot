import cv2

# ===== Load Video =====
video_file = r"C:\Users\user\Downloads\football_highlights\liverpool_vs_totenham.mp4"   # your mp4 file
cap = cv2.VideoCapture(video_file)

if not cap.isOpened():
    raise ValueError("❌ Could not open video file")

# ===== Get Video Info =====
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = frame_count / fps

print(f"FPS: {fps}")
print(f"Frame count: {frame_count}")
print(f"Video duration: {duration:.2f} seconds")

# ===== Loop through first few frames =====
for i in range(5):  # show first 5 frames
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Frame", frame)
    cv2.waitKey(500)  # show each frame for 500ms

cap.release()
cv2.destroyAllWindows()
