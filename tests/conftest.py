import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from app.config import AppConfig
from app.engine import InferenceEngine
from app.model import TinyConfig
from app.web import create_app


@pytest.fixture
def model_cfg():
    return TinyConfig(vocab_size=32, dim=24, n_layers=2, n_heads=2,
                      mlp_hidden=32, max_pos=128, seed=777)


@pytest.fixture
def engine(model_cfg):
    return InferenceEngine(config=model_cfg, page_size=4, max_pages=20)


@pytest.fixture
def app(engine):
    return create_app(engine=engine)


@pytest.fixture
def client(app):
    return app.test_client()
