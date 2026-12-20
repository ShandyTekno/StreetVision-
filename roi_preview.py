
import cv2
import numpy as np

video = cv2.VideoCapture("cctv_30_detik.mp4")

if not video.isOpened():
    print("Video tidak dapat dibuka!")
    exit()

ret, frame = video.read()

if not ret:
    print("Gagal membaca frame!")
    exit()

# Area jalan utama, koordinat perkiraan



main_road = np.array([
    # Batas kiri jalan dari atas ke bawah
    [560, 0],
    [520, 100],
    [470, 220],
    [400, 350],
    [300, 480],
    [200, 600],
    [90, 710],

    # Batas bawah gambar
    [1280, 710],

    # Batas paling kanan gambar
    [1280, 300],
    [1250, 170],
    [1160, 45],

    # Lekukan kanan mengikuti coretan oranye
    [1130, 120],
    [1130, 250],
    [1110, 340],
    [1060, 400],
    [1000, 430],
    [920, 430],
    [850, 420],
    [800, 390],
    [760, 330],
    [730, 250],
    [700, 150],
    [620, 0]

], dtype=np.int32)




# Gambar polygon ROI
cv2.polylines(
    frame,
    [main_road],
    True,
    (0, 255, 0),
    3
)

# Beri label
cv2.putText(
    frame,
    "ROAD ROI",
    (520, 350),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.imwrite("roi_preview.jpg", frame)

cv2.imshow("StreetVision AI - Road ROI", frame)
cv2.waitKey(0)

video.release()
cv2.destroyAllWindows()
