from unittest.mock import MagicMock

import psycopg2
import pytest

from services.api.database import log_prediction


@pytest.fixture
def mock_connection(monkeypatch):
    conn = MagicMock()
    cursor = conn.cursor.return_value.__enter__.return_value

    monkeypatch.setattr(
        "services.api.database.get_connection",
        lambda: conn,
    )

    return conn, cursor


@pytest.fixture
def prediction():
    return {
        "order_id": "test-001",
        "features": {"promised_days_from_approval": 10},
        "late_probability": 0.25,
        "flagged": True,
        "model_version": "1",
        "source": "frontend",
    }


def test_log_prediction(mock_connection, prediction):
    conn, cursor = mock_connection

    log_prediction(**prediction)

    cursor.execute.assert_called_once()

    query, params = cursor.execute.call_args.args

    # Verify the correct table and parameterized SQL.
    assert "INSERT INTO predictions" in query
    assert query.count("%s") == 6

    # Verify the inserted values.
    assert params[0] == prediction["order_id"]
    assert params[1].adapted == prediction["features"]
    assert params[2] == prediction["late_probability"]
    assert params[3] == prediction["flagged"]
    assert params[4] == prediction["model_version"]
    assert params[5] == prediction["source"]

    # Verify successful transaction context exit.
    conn.__exit__.assert_called_once_with(None, None, None)

    # Verify the connection is closed.
    conn.close.assert_called_once()


def test_connection_closed_on_failure(mock_connection, prediction):
    conn, cursor = mock_connection

    cursor.execute.side_effect = psycopg2.OperationalError("Database error")

    with pytest.raises(psycopg2.OperationalError):
        log_prediction(**prediction)

    # Verify the transaction context receives the exception.
    assert conn.__exit__.call_args.args[0] is (psycopg2.OperationalError)

    # Verify the connection closes even after failure.
    conn.close.assert_called_once()
