FROM python:3.10-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y libglib2.0-0 libsm6 libxext6 libxrender-dev libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt backend/

# Install CPU-only PyTorch first (smaller), then remaining deps
RUN pip install --no-cache-dir --timeout 300 --retries 5 \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --timeout 300 --retries 5 \
    -r backend/requirements.txt

# Copy source code and models to maintain import paths exactly as they are
COPY src/ ./src/
COPY models/ ./models/
COPY backend/ ./backend/

# Cloud Run compatibility using $PORT env var (default to 8000 if not set)
ENV PORT=8000
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
