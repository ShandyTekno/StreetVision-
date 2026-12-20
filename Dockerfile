FROM python:3.11-slim

# Install FFmpeg (live HLS/RTSP streaming) and minimal OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root uid 1000
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=7860

WORKDIR /home/user/app

# Install lightweight CPU-only PyTorch first (keeps Docker image small & fast to build)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source owned by uid 1000 so cameras.json can be updated at runtime
COPY --chown=user:user app.py detector.py auto_calibrator.py cameras.json custom_bytetrack.yaml ./
COPY --chown=user:user static ./static

USER user

# Pre-download YOLOv8n weights during build so container startup is instant
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
