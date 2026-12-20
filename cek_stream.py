
import requests

url = "https://seribuwajah.bandarlampungkota.go.id/cctv_300/main_stream.m3u8"

headers = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://seribuwajah.bandarlampungkota.go.id/map"
}

try:
    response = requests.get(
        url,
        headers=headers,
        timeout=15
    )

    print("Status:", response.status_code)
    print("Content-Type:", response.headers.get("Content-Type"))
    print("Isi playlist:")
    print(response.text[:2000])

except Exception as e:
    print("Error:", e)
