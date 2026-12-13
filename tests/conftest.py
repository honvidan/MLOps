import logging
from pathlib import Path

import pandas as pd
import pytest

from docclass import config
from docclass.data import load_dataset

logging.getLogger("httpx").setLevel(logging.WARNING)

CLEAR_EXAMPLES = {
    "Sports": "Manchester United came from behind to beat Chelsea 2-1 in the Premier League on Sunday "
              "as the striker scored twice in the second half.",
    "Business": "Oil prices climbed to a record high on Tuesday as investors worried about supply, "
                "pushing airline stocks lower and the dollar up against the euro.",
    "Sci/Tech": "Microsoft released a security update for Windows to fix a flaw that let hackers take "
                "control of computers through the Internet Explorer web browser.",
    "World": "Iraqi insurgents attacked a police station north of Baghdad on Monday, killing several "
             "officers, while the prime minister called for calm ahead of elections.",
}


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def trained() -> Path:
    """Đảm bảo có champion; nếu chưa có (chưa chạy `dvc repro`) thì train nhanh baseline."""
    from docclass.model_io import champion_name
    try:
        champion_name()
    except FileNotFoundError:
        from docclass import champion, train_baseline
        train_baseline.run(sample=20_000, log_model=False)
        champion.run(use_registry=False)
    return config.MODELS_DIR


@pytest.fixture(scope="session")
def predictor(trained):
    from docclass.predictor import Predictor
    return Predictor.load(trained)


@pytest.fixture(scope="session")
def test_df(trained) -> pd.DataFrame:
    from docclass.training import eval_sets
    return eval_sets()[2]


@pytest.fixture
def clear_examples() -> dict:
    return dict(CLEAR_EXAMPLES)


@pytest.fixture
def tmp_feedback_db(tmp_path, monkeypatch) -> Path:
    db = tmp_path / "feedback.db"
    monkeypatch.setattr(config, "FEEDBACK_DB", db)
    return db


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """MODELS_DIR / REPORTS_DIR / MLflow tạm để test train-retrain không đụng model thật."""
    for attr, sub in (("MODELS_DIR", "models"), ("REPORTS_DIR", "reports")):
        (tmp_path / sub).mkdir()
        monkeypatch.setattr(config, attr, tmp_path / sub)
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.delenv("MLFLOW_MODEL_URI", raising=False)
    return tmp_path
