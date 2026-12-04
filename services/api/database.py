import os

import psycopg2
from psycopg2.extras import Json


def get_connection():
    """Connect to PostgreSQL using environment variables."""
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5,
    )


def log_prediction(
    order_id: str,
    features: dict,
    late_probability: float,
    flagged: bool,
    model_version: str,
    source: str,
) -> None:
    """Store a prediction and its input features in PostgreSQL."""

    query = """
        INSERT INTO predictions (
            order_id,
            features,
            late_probability,
            flagged,
            model_version,
            source
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """

    conn = get_connection()

    try:
        with conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    query,
                    (
                        order_id,
                        Json(features),
                        late_probability,
                        flagged,
                        model_version,
                        source,
                    ),
                )
    finally:
        conn.close()
