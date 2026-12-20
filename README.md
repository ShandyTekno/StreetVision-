---
title: StreetVision AI
emoji: 🚦
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# StreetVision AI — Smart City Traffic Intelligence

Sistem monitoring lalu lintas dan estimasi kecepatan kendaraan **real-time** berbasis Computer Vision (**YOLOv8n + ByteTrack + 4-Point Homography & AI Auto-Kalibrasi**) dengan antarmuka web modern (FastAPI + Tailwind CSS).

## Fitur Utama
- **Multi-Camera Live Monitoring:** Mendukung stream HLS (`.m3u8`), RTSP, dan rekaman lokal `.mp4` melalui pipeline FFmpeg + auto-reconnect.
- **Deteksi & Pelacakan Kendaraan:** Klasifikasi 4 kategori (`Mobil`, `Motor`, `Bus`, `Truk`) menggunakan YOLOv8n dan ByteTrack dengan *majority class voting*.
- **Kalibrasi 4-Point Homography & AI Auto-Kalibrasi:** Kalibrasi manual interaktif via Canvas (klik & drag 4 sudut) atau otomatis berbasis *trajectory clustering* + *vanishing point*.
- **Dashboard Analitik & Riwayat CSV:** Speed gauge real-time, grafik volume & distribusi kendaraan, filter log riwayat, serta ekspor CSV.

## Menjalankan Secara Lokal
```powershell
pip install -r requirements.txt
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```
Buka `http://localhost:8000` di browser.

## Deploy ke Hugging Face Spaces (Docker)
1. Buat Space baru di https://huggingface.co/new-space dengan SDK **Docker (Blank)** dan hardware **CPU basic (Free)**.
2. Push repository ini ke remote Hugging Face Space (atau hubungkan via GitHub).
3. Tunggu proses build selesai (~3–5 menit) — aplikasi langsung aktif di URL Space publik tanpa perlu menjalankan terminal lokal.
