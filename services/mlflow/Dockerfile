FROM python:3.12-slim

# Same versions as requirements-dev.txt. psycopg2 lets MLflow keep its run records in Postgres.
# opentelemetry is pinned because 1.46.0 breaks the FastAPI server inside mlflow.
RUN pip install --no-cache-dir mlflow==3.18.0 psycopg2-binary==2.9.13 \
    opentelemetry-api==1.45.3 opentelemetry-sdk==1.45.3 opentelemetry-proto==1.45.3 opentelemetry-semantic-conventions==0.66b3

EXPOSE 5000
