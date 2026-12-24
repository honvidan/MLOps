"""Integration test continuous training (baseline nhỏ trong thư mục tạm):
bảo toàn tập test bất biến, lọc spam/mâu thuẫn nhãn, replay tích lũy và cập nhật reference_stats.json."""
import json

import pandas as pd
import pytest

from docclass import config
from docclass.feedback import FeedbackStore
from docclass.retrain import curate_feedback
from docclass.training import eval_sets

pytestmark = pytest.mark.slow


@pytest.fixture
def baseline_ws(workspace):
    from docclass import champion, train_baseline
    train_baseline.run(sample=3000, log_model=False)
    champion.run(use_registry=False)
    train, _, test = eval_sets()
    # Bài train không nằm trong mẫu 3.000 bài: đóng vai feedback mới (tập val và test đều bị chặn)
    unseen = train[~train["text"].isin(eval_sets(3000)[0]["text"])]
    return workspace, unseen, test


def _fill(store, df, label_fn):
    for _, row in df.iterrows():
        store.add(row["text"], label_fn(row), predicted_label="World")


def test_curate_feedback_blocks_spam_and_conflicts():
    rows = pd.DataFrame([
        {"id": 1, "text": "Spam repeated sentence here", "correct_label": "Sports"},
        {"id": 2, "text": "Spam repeated sentence here!", "correct_label": "Sports"},
        {"id": 3, "text": "Spam repeated sentence here", "correct_label": "Sports"},
        {"id": 4, "text": "Ambiguous contested article", "correct_label": "World"},
        {"id": 5, "text": "Ambiguous contested article", "correct_label": "Business"},
    ])
    clean, quarantined, stats = curate_feedback(rows, min_consensus_ratio=0.67)
    assert len(clean) == 1 and clean.iloc[0]["_member_ids"] == [1, 2, 3]
    assert set(quarantined) == {4, 5}
    assert stats["duplicates_collapsed"] == 2 and stats["quarantined_conflicts"] == 2


def test_two_of_three_votes_reach_consensus():
    rows = pd.DataFrame([{"id": i, "text": "Same contested article", "correct_label": lab}
                         for i, lab in enumerate(["World", "World", "Business"], start=1)])
    clean, quarantined, _ = curate_feedback(rows, min_consensus_ratio=0.67)
    assert clean["correct_label"].tolist() == ["World"] and quarantined == []


def test_retrain_promotes_with_correct_feedback(baseline_ws):
    from docclass.model_io import load_model, read_metadata
    from docclass.retrain import run
    tmp, unseen, test = baseline_ws
    store = FeedbackStore(tmp / "fb.db")
    # Feedback mô phỏng luồng vận hành từ bài model chưa thấy lúc train 3k bài
    model, _ = load_model("baseline")
    pool = unseen.sample(5000, random_state=1)
    wrong = pool[model.predict(pool["text"].tolist()) != pool["label"]]
    _fill(store, wrong.sample(40, random_state=1), lambda r: r["label"])
    res = run(min_feedback=20, store=store, register=True, train_sample=3000, trigger="feedback")
    assert res["status"] == "promoted", json.dumps(res)
    assert res["test_rows_immutable"] == len(test)
    assert res["feedback_used"] == 32 and res["feedback_holdout"] == 8
    assert len(store.to_frame(only_unused=True)) == 8
    assert list((config.MODELS_DIR / "archive").glob("baseline_v*"))
    meta = json.loads((config.MODELS_DIR / "baseline" / "metadata.json").read_text())
    assert meta["trigger"] == "feedback" and meta["version"] == res["new_version"]
    assert read_metadata("baseline")["version"] == res["new_version"]
    assert (config.MODELS_DIR / "reference_stats.json").exists()
    assert (config.REPORTS_DIR / "last_retrain.json").exists()
    assert not (config.MODELS_DIR / ".candidate" / "baseline").exists()


def test_retrain_quarantines_test_overlap_without_mutating_test(baseline_ws):
    from docclass.retrain import run
    tmp, _, test = baseline_ws
    store = FeedbackStore(tmp / "fb.db")
    _fill(store, test.head(25), lambda r: r["label"])
    res = run(min_feedback=20, store=store, register=False, train_sample=3000)
    assert res["status"] == "skipped"
    assert res["curation"]["excluded_test_overlap"] == 25
    assert store.stats()["quarantined"] == 25 and store.stats()["unused"] == 0


def test_retrain_quarantines_validation_overlap(baseline_ws):
    from docclass.data import load_dataset
    from docclass.retrain import run
    tmp, _, _ = baseline_ws
    store = FeedbackStore(tmp / "fb.db")
    _fill(store, load_dataset()[1].head(25), lambda r: r["label"])
    res = run(min_feedback=20, store=store, register=False, train_sample=3000)
    assert res["status"] == "skipped"
    assert res["curation"]["excluded_val_overlap"] == 25
    assert res["curation"]["excluded_test_overlap"] == 0
    assert store.get(1)["note"] == "overlaps_validation"
    assert store.stats()["quarantined"] == 25 and store.stats()["new"] == 0


def test_retrain_rejects_poisoned_feedback(baseline_ws):
    from docclass.retrain import run
    tmp, unseen, _ = baseline_ws
    store = FeedbackStore(tmp / "fb.db")
    _fill(store, unseen[unseen["label"] == "Sports"].sample(60, random_state=2), lambda r: "Business")
    before = (config.MODELS_DIR / "baseline" / "model.joblib").read_bytes()
    res = run(min_feedback=20, feedback_weight=100, store=store, register=False, train_sample=3000)
    assert res["status"] == "rejected", json.dumps(res)
    assert (config.MODELS_DIR / "baseline" / "model.joblib").read_bytes() == before
    assert len(store.to_frame(only_unused=True)) == 60
    # vẫn giữ để học sau này, nhưng không tự kích hoạt thêm vòng retrain nào
    assert store.stats()["new"] == 0


def test_rejected_model_does_not_take_challenger_alias(baseline_ws):
    import mlflow

    from docclass.retrain import run
    tmp, unseen, _ = baseline_ws
    store = FeedbackStore(tmp / "fb.db")
    _fill(store, unseen[unseen["label"] == "Sports"].sample(60, random_state=2), lambda r: "Business")
    res = run(min_feedback=20, feedback_weight=100, store=store, register=True, train_sample=3000)
    assert res["status"] == "rejected", json.dumps(res)
    client = mlflow.MlflowClient(config.MLFLOW_TRACKING_URI)
    assert client.get_registered_model(config.REGISTERED_MODEL_NAME).aliases == {}
    assert client.get_model_version(config.REGISTERED_MODEL_NAME, "1").tags["decision"] == "rejected"


def test_retrain_skips_without_enough_feedback(baseline_ws):
    from docclass.retrain import run
    tmp, _, _ = baseline_ws
    assert run(store=FeedbackStore(tmp / "fb.db"))["status"] == "skipped"
    assert run(store=FeedbackStore(tmp / "fb.db"), trigger="drift")["status"] == "skipped"
