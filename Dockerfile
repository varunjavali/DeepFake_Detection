FROM python:3.11-slim

# Install system dependencies (FIXED)
RUN apt-get update && apt-get install -y \
    curl \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements
COPY backend/requirements.txt .

# Install PyTorch CPU
RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

# Copy code
COPY backend/ .

# Create weights dir
RUN mkdir -p /app/weights

EXPOSE 8000

# FIXED healthcheck
HEALTHCHECK CMD curl --fail http://localhost:8000 || exit 1

# Run app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]