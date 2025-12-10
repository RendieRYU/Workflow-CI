# Gunakan base image Python yang ringan
FROM python:3.9-slim

# Set folder kerja di dalam container
WORKDIR /app

# Copy requirements dan install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh kode dan data
COPY . .

# Perintah yang dijalankan saat container nyala
CMD ["python", "modelling.py"]