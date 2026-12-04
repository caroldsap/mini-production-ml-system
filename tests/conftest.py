import subprocess
import sys

import pytest

from src import config as C


@pytest.fixture(scope="session", autouse=True)
def _ensure_artifacts():
    if not (C.ARTIFACT_DIR / "model.joblib").exists():
        subprocess.run([sys.executable, "-m", "src.train"], check=True, cwd=C.ROOT)


@pytest.fixture(scope="session")
def app():
    from src.serving.app import create_app
    return create_app()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture(scope="session")
def good_payload():
    return {"transaction_id": "T-1", "step": 610, "type": "TRANSFER", "amount": 250000.0,
            "oldbalance_org": 250000.0, "newbalance_orig": 0.0, "oldbalance_dest": 0.0,
            "newbalance_dest": 250000.0, "dest_is_merchant": False}
