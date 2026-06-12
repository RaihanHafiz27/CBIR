# Menggunakan base image Python resmi yang stabil
FROM python:3.10-slim

# Set folder kerja di dalam server virtual Docker
WORKDIR /app

# Install dependensi sistem OS Linux yang dibutuhkan oleh TensorFlow/OpenCV jika ada
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy file requirements dan install library Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh isi folder proyek lokal ke dalam docker
COPY . .

# Buka port standar (Railway akan otomatis mengarahkan port ini)
EXPOSE 5000

# Jalankan Flask menggunakan Gunicorn production server
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app", "--timeout", "120"]