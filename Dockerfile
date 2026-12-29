# MaintainIQ application image. Render overrides CMD with scripts/start_api.sh.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && pip install -r requirements.txt \
    && useradd --create-home --uid 10001 appuser

COPY --chown=appuser:appuser . .

RUN mkdir -p /app/data/raw /app/data/processed /app/data/synthetic /app/logs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501 8000

CMD ["streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]
