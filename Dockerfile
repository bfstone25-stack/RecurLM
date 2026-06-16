FROM python:3.11-slim

WORKDIR /app

# System deps: ffmpeg for Whisper audio, build tools for C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        build-essential \
        libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch first (avoids pulling 2GB CUDA wheels on macOS / no-GPU hosts).
# On GPU hosts set BUILD_TARGET=gpu in docker build args to get CUDA wheels instead.
ARG BUILD_TARGET=cpu
RUN if [ "$BUILD_TARGET" = "gpu" ]; then \
        pip install --no-cache-dir torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121; \
    else \
        pip install --no-cache-dir torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu; \
    fi

COPY requirements.txt .
RUN grep -v "^torch" requirements.txt > /tmp/req_no_torch.txt && \
    pip install --no-cache-dir -r /tmp/req_no_torch.txt

COPY . .

ENV PYTHONPATH=/app

EXPOSE 8000 8001

CMD ["python", "app/main.py"]
