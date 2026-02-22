# ═══════════════════════════════════════════════════════════════════════
#  Drone Visual Odometry — SuperPoint + LightGlue
#  ARM64/CPU Image for Apple Silicon (MacBook M1/M2/M3)
# ═══════════════════════════════════════════════════════════════════════
FROM python:3.11-slim

# ── System dependencies (minimal for OpenCV and Git) ──
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Install Python dependencies ──
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# ── Copy application code ──
COPY drone_vo_superpoint.py .

# ── Pre-download model weights (CPU mode) ──
RUN python -c "import torch; from lightglue import SuperPoint, LightGlue; device = torch.device('cpu'); SuperPoint(max_num_keypoints=512).eval().to(device); LightGlue(features='superpoint').eval().to(device); print('[OK] Model weights cached for CPU.')"

# ── Runtime configuration ──
# PYTHONUNBUFFERED=1 ensures all print() calls appear immediately in `docker run` logs
ENV PYTHONUNBUFFERED=1
ENV PYTHONIOENCODING=UTF-8
ENV VIDEO_PATH=/data/video.MP4
ENV OUTPUT_DIR=/output

CMD ["python", "drone_vo_superpoint.py"]