# Pipeline container (decision 8): trains once if no champion exists, then serves the
# retrain and monitor deployments. Built from the repo root because it needs src/, flows/
# and the raw data (see Dockerfile.dockerignore next to this file).
FROM python:3.12-slim

WORKDIR /app

COPY services/pipeline/requirements.txt services/pipeline/requirements.txt
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r services/pipeline/requirements.txt

COPY src/ src/
COPY flows/ flows/
COPY data/raw/ data/raw/
COPY data/reference/ data/reference/

# src/ for olist_mlops, the repo root for flows.*; unbuffered so logs reach docker compose.
ENV PYTHONPATH=/app/src:/app \
    PYTHONUNBUFFERED=1

CMD ["python", "-m", "flows.serve"]
