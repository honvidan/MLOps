"""Integration test continuous training (baseline nhỏ trong thư mục tạm)."""
import json

import pytest

from docclass import config
from docclass.feedback import FeedbackStore
from docclass.training import eval_sets

pytestmark = pytest.mark.slow


@pytest.fixture
def baseline_ws(workspace):
    from docclass import champion, train_baseline
    train_baseline.run(sample=3000, log_model=False)
    champion.run(use_registry=False)
    return workspace, eval_sets()[2]


def _fill(store, df, label_fn):
    for _, row in df.iterrows():
        store.add(row["text"], label_fn(row), predicted_label="World")


def test_retrain_promotes_with_correct_feedback(baseline_ws):
    from docclass.retrain import run
    tmp, test = baseline_ws
    store = FeedbackStore(tmp / "fb.db")
    # Feedback thật là các dự đoán sai đã được người xử lý sửa
    from docclass.model_io import load_model
    model, _ = load_model("baseline")
    wrong = test[model.predict(test["text"].tolist()) != test["label"]]
    _fill(store, wrong.sample(40, random_state=1), lambda r: r["label"])
    res = run(min_feedback=20, store=store, register=True, train_sample=3000, trigger="feedback")
    assert res["status"] == "promoted", json.dumps(res)
    assert res["feedback_used"] == 32 and res["feedback_holdout"] == 8
    assert len(store.to_frame(only_unused=True)) == 8
    assert list((config.MODELS_DIR / "archive").glob("baseline_v*"))
    meta = json.loads((config.MODELS_DIR / "baseline" / "metadata.json").read_text())
    assert meta["trigger"] == "feedback" and meta["version"] == res["new_version"]
    from docclass.model_io import read_metadata
    assert read_metadata("baseline")["version"] == res["new_version"]
    assert (config.REPORTS_DIR / "last_retrain.json").exists()
    assert not (config.MODELS_DIR / ".candidate" / "baseline").exists()


def test_retrain_rejects_poisoned_feedback(baseline_ws):
    from docclass.retrain import run
    tmp, test = baseline_ws
    store = FeedbackStore(tmp / "fb.db")
    _fill(store, test[test["label"] == "Sports"].sample(60, random_state=2), lambda r: "Business")
    before = (config.MODELS_DIR / "baseline" / "model.joblib").read_bytes()
    res = run(min_feedback=20, feedback_weight=100, store=store, register=False, train_sample=3000)
    assert res["status"] == "rejected", json.dumps(res)
    assert (config.MODELS_DIR / "baseline" / "model.joblib").read_bytes() == before
    assert len(store.to_frame(only_unused=True)) == 60


def test_retrain_skips_without_enough_feedback(baseline_ws):
    from docclass.retrain import run
    tmp, _ = baseline_ws
    assert run(store=FeedbackStore(tmp / "fb.db"))["status"] == "skipped"
    assert run(store=FeedbackStore(tmp / "fb.db"), trigger="drift")["status"] == "skipped"
