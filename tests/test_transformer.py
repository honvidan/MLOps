"""Đường DistilBERT với checkpoint tí hon tạo cục bộ (không tải từ HuggingFace): fine-tune, MLflow pyfunc,
registry, phục vụ, giải thích, retrain từ champion. Bỏ qua nếu chưa cài torch/transformers."""
import json

import numpy as np
import pytest

from docclass import config

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    from docclass.data import load_dataset
    from scripts.make_tiny_distilbert import build
    texts = load_dataset()[0]["text"].head(5000)
    return build(tmp_path_factory.mktemp("tiny") / "ckpt", texts, vocab_size=3000, dim=32, layers=1)


@pytest.fixture
def distil_ws(workspace, tiny_checkpoint, monkeypatch):
    from docclass import champion, train_baseline, train_distilbert
    from docclass import params as params_mod
    real = params_mod.load_params

    def fake(section=None, path=None):
        p = real(section, path)
        if section == "distilbert":
            p.update(checkpoint=str(tiny_checkpoint), train_sample=1200, epochs=1, lr=5e-4, batch_size=32,
                     max_length=64)
        if section == "eval":
            p.update(val_sample=400, test_sample=600)
        if section == "select":
            p.update(min_val_macro_f1=0.0)
        return p
    for mod in ("docclass.training", "docclass.train_distilbert", "docclass.champion", "docclass.retrain"):
        monkeypatch.setattr(f"{mod}.load_params", fake)
    train_baseline.run(sample=2000)
    meta = train_distilbert.run()
    info = champion.run()
    return workspace, meta, info


def test_train_register_and_serve(distil_ws, monkeypatch):
    from docclass.model_io import load_from_registry
    from docclass.predictor import Predictor
    _, meta, info = distil_ws
    assert meta["model_uri"] and set(info["versions"]) == {"baseline", "distilbert"}
    assert (config.REPORTS_DIR / "metrics_distilbert.json").exists()
    clf = load_from_registry(f"models:/{config.REGISTERED_MODEL_NAME}/{info['versions']['distilbert']}")
    assert clf.predict_proba(["stocks fell"]).shape == (1, 4)

    monkeypatch.setenv("MODEL_NAME", "distilbert")
    pred = Predictor.load()
    assert pred.name == "distilbert"
    assert meta["ood_method"] == "mahalanobis" and pred.has_ood_scorer and clf.ood_scorer is not None
    proba, score = pred.model.predict_proba_and_score(["the team won the game", "stocks fell"])
    np.testing.assert_allclose(proba, pred.model.predict_proba(["the team won the game", "stocks fell"]), atol=1e-6)
    assert ((score > 0) & (score <= 1)).all()
    r = pred.predict(["the team won the game"])[0]
    assert r["oov_ratio"] == 0.0 and r["label"] in pred.classes + ["unknown"]
    assert pred.explain("the team won the game", method="auto", num_samples=60)["method"] == "lime"


def test_only_all_caps_text_is_normalised():
    from docclass.transformer import _is_shouting
    assert _is_shouting("OIL PRICES CLIMB TO A RECORD HIGH")
    assert not _is_shouting("Oil prices climb as OPEC and NATO meet") and not _is_shouting("NASA")


def test_pretrained_skips_training_and_keeps_weights(distil_ws, monkeypatch, tmp_path):
    from docclass import train_distilbert
    from docclass.transformer import TransformerClassifier
    src = tmp_path / "from_colab"
    clf = TransformerClassifier.load(config.MODELS_DIR / "distilbert")
    clf.ood_scorer = None                                     # model tải từ Colab chưa có scorer
    clf.save(src)
    assert not (src / "ood_scorer.npz").exists()
    monkeypatch.setattr(train_distilbert, "fine_tune", lambda *a, **k: pytest.fail("không được train lại"))
    meta = train_distilbert.run(pretrained=src, log_model=False)
    new = TransformerClassifier.load(config.MODELS_DIR / "distilbert")
    assert new.ood_scorer is not None and "train_time_s" not in meta["metrics"]
    np.testing.assert_allclose(new.predict_logits(["stocks fell"]), clf.predict_logits(["stocks fell"]), atol=1e-5)


def test_retrain_distilbert_from_champion(distil_ws, monkeypatch):
    from docclass.feedback import FeedbackStore
    from docclass.model_io import write_champion
    from docclass.retrain import run
    from docclass.training import eval_sets
    from docclass.transformer import TransformerClassifier, _encode_batch
    tmp, _, info = distil_ws
    write_champion({**info, "champion": "distilbert", "challenger": "baseline"})
    store = FeedbackStore(tmp / "fb.db")
    # Lấy feedback từ tập val (ngoài tập test chuẩn) để kiểm thử đúng luồng chống leakage test
    for _, row in eval_sets()[1].sample(30, random_state=0).iterrows():
        store.add(row["text"], row["label"], predicted_label="World")
    res = run(min_feedback=10, store=store, replay_sample=300, tolerance=1.0, trigger="drift",
              drift={"vocab_js": 0.3})
    assert res["model_name"] == "distilbert" and res["status"] == "promoted", res
    meta = json.loads((config.MODELS_DIR / "distilbert" / "metadata.json").read_text())
    assert meta["trigger"] == "drift" and meta["retrained_from"]
    assert meta["ood_method"] == "mahalanobis" and (config.MODELS_DIR / "distilbert" / "ood_scorer.npz").exists()
    assert meta["base_checkpoint"] == "ckpt"                  # vẫn nhớ checkpoint gốc sau khi retrain
    assert "temperature" in meta
    assert list((config.MODELS_DIR / "archive").glob("distilbert_v*"))

    # Kiểm tra Head+Tail truncation giữ cả phần mở đầu và phần kết bài dài
    clf = TransformerClassifier.load(config.MODELS_DIR / "distilbert")
    long_text = " ".join(["stocks"] * 40 + ["middle"] * 80 + ["market"] * 20)
    enc = _encode_batch(clf.tokenizer, [long_text], max_length=24, strategy="head_tail")
    assert enc["input_ids"].shape == (1, 24)
    decoded = clf.tokenizer.decode(enc["input_ids"][0])
    assert "stocks" in decoded and "market" in decoded
