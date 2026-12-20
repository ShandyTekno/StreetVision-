
import requests
from urllib.parse import urljoin

playlist_url = (
    "https://seribuwajah.bandarlampungkota.go.id/"
    "cctv_300/main_stream.m3u8"
)

headers = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://seribuwajah.bandarlampungkota.go.id/map"
}

try:
    response = requests.get(
        playlist_url,
        headers=headers,
        timeout=15
    )
    response.raise_for_status()

    lines = response.text.splitlines()

    segments = [
        line.strip()
        for line in lines
        if line.strip().endswith(".ts")
    ]

    if not segments:
        print("Segmen video tidak ditemukan!")
    else:
        segment_url = urljoin(
            playlist_url,
            segments[0]
        )

        print("Menguji segmen:", segments[0])

        video = requests.get(
            segment_url,
            headers=headers,
            timeout=20
        )

        print("Status:", video.status_code)
        print("Content-Type:",
              video.headers.get("Content-Type"))
        print("Ukuran:", len(video.content), "bytes")

        if video.status_code == 200 and len(video.content) > 0:
            print("BERHASIL: Segmen video berhasil diambil!")
        else:
            print("GAGAL: Segmen video tidak dapat diambil.")

except Exception as e:
    print("Error:", e)
