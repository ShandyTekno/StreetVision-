
import requests
import cv2
from urllib.parse import urljoin

playlist_url = (
    "https://seribuwajah.bandarlampungkota.go.id/"
    "cctv_300/main_stream.m3u8"
)

headers = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://seribuwajah.bandarlampungkota.go.id/map"
}

# Ambil playlist
response = requests.get(
    playlist_url,
    headers=headers,
    timeout=15
)
response.raise_for_status()

segments = [
    line.strip()
    for line in response.text.splitlines()
    if line.strip().endswith(".ts")
]

if not segments:
    raise Exception("Segmen video tidak ditemukan")

# Ambil satu segmen
segment_url = urljoin(playlist_url, segments[0])

video = requests.get(
    segment_url,
    headers=headers,
    timeout=20
)
video.raise_for_status()

with open("sample.ts", "wb") as file:
    file.write(video.content)

print("Video berhasil disimpan!")

# Baca video dengan OpenCV
cap = cv2.VideoCapture("sample.ts")

if not cap.isOpened():
    print("OpenCV gagal membuka video!")
else:
    print("OpenCV berhasil membaca video!")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        cv2.imshow(
            "StreetVision AI - CCTV Bandar Lampung",
            frame
        )

        if cv2.waitKey(25) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
