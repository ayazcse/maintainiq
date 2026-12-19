# MaintainIQ — data/model artifacts are baked into the image for quick free-tier startup.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    N_MACHINES=60 \
    SENSOR_INTERVAL_HOURS=24 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Smaller cloud-only demo data keeps Render's 512 MB free instance responsive.
# The repository's local/full simulation defaults remain 300 machines and 6-hour readings.
RUN python scripts/run_pipeline.py

EXPOSE 8501 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
