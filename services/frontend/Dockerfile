FROM python:3.12-slim

WORKDIR /app

COPY services/frontend/requirements.txt requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ src/

RUN pip install --no-cache-dir -e .

# Only the two small reference files the form needs: zip coordinates and category names.
COPY data/reference/zip_lookup.parquet data/reference/zip_lookup.parquet
COPY data/raw/product_category_name_translation.csv.gz data/raw/product_category_name_translation.csv.gz

COPY services/frontend/ services/frontend/

EXPOSE 8080

CMD ["python", "-m", "flask", "--app", "services.frontend.app", "run", "--host", "0.0.0.0", "--port", "8080"]
