FROM python:3.12-slim

# Same versions as requirements-dev.txt; prefect already includes the Postgres driver (asyncpg).
# opentelemetry is pinned because 1.46.0 breaks the FastAPI server inside prefect.
RUN pip install --no-cache-dir prefect==3.9.4 \
    opentelemetry-api==1.45.3 opentelemetry-sdk==1.45.3 opentelemetry-proto==1.45.3 opentelemetry-semantic-conventions==0.66b3

EXPOSE 4200
