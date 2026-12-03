import os
import time

import pytest
import requests

# These tests talk to a running API container, so they only run when CI (or you) points
# them at one, e.g. INTEGRATION_API_URL=http://localhost:8000 pytest tests/integration.
# A plain `pytest` on a laptop without the container skips them instead of failing.
API_URL = os.getenv("INTEGRATION_API_URL")


def pytest_collection_modifyitems(config, items):
    if API_URL:
        return
    skip = pytest.mark.skip(reason="set INTEGRATION_API_URL to run against a live API")
    for item in items:
        # Path parts work with / and \ alike, so this also skips on Windows.
        if "integration" in item.path.parts:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def api_url():
    if not API_URL:
        pytest.skip("set INTEGRATION_API_URL to run against a live API")
    # The container needs a few seconds to load the model, so wait for /health
    # instead of failing on the first connection refused (capped at 60 s).
    deadline = time.time() + 60
    while True:
        try:
            if requests.get(f"{API_URL}/health", timeout=2).status_code == 200:
                return API_URL
        except requests.ConnectionError:
            pass
        if time.time() > deadline:
            pytest.fail(f"API at {API_URL} did not become healthy within 60 s")
        time.sleep(1)
