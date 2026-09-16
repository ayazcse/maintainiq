# MaintainIQ — application container
# NOTE: written to standard patterns but NOT verified against a live Docker
# daemon in the environment this project was built in (no Docker service
# available there — see docs/deployment.md for exactly what was and wasn't
# tested). Treat as a documented starting point, validate on your machine.

FROM python:3.12-slim

WORKDIR /app

# System deps for psycopg2 (only needed if DB_ENGINE=postgres)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: run the Streamlit app. Override CMD to run the API or the
# pipeline orchestrator instead, e.g.:
#   docker run <image> python scripts/run_pipeline.py
#   docker run <image> uvicorn src.api.main:app --host 0.0.0.0 --port 8000
EXPOSE 8501 8000

CMD ["streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]
