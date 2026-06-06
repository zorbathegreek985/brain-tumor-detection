# ============================================================
# Brain Tumor Detection - Streamlit deployment image
# ============================================================
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# System deps for OpenCV / Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching).
# Use the CPU build of TensorFlow for smaller, portable images.
COPY requirements.txt .
RUN sed 's/^tensorflow==.*/tensorflow-cpu==2.21.0/' requirements.txt > req.cpu.txt \
    && pip install --upgrade pip \
    && pip install -r req.cpu.txt

# Copy the project
COPY . .

EXPOSE 8501

# Container healthcheck against Streamlit's health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
