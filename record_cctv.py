
import subprocess

CCTV_URL = "https://seribuwajah.bandarlampungkota.go.id/cctv_20/main_stream.m3u8"

OUTPUT_FILE = "cctv_depan_gereja.mp4"

print("Merekam CCTV Jalan Pangeran Antasari...")
print("Durasi rekaman: 30 detik")

command = [
    "ffmpeg",
    "-y",
    "-user_agent", "Mozilla/5.0",
    "-referer", "https://seribuwajah.bandarlampungkota.go.id/map",
    "-i", CCTV_URL,
    "-t", "30",
    "-an",
    "-c:v", "libx264",
    "-preset", "ultrafast",
    "-pix_fmt", "yuv420p",
    OUTPUT_FILE
]

try:
    subprocess.run(command, check=True)
    print(f"\nRekaman berhasil disimpan: {OUTPUT_FILE}")

except FileNotFoundError:
    print("FFmpeg tidak ditemukan. Periksa instalasi FFmpeg.")

except subprocess.CalledProcessError:
    print("Gagal merekam CCTV. Periksa koneksi atau sumber streaming.")
