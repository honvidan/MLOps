"""Unit test baseline TF-IDF + LogReg và luật chọn champion/challenger."""
import json

import numpy as np

from docclass import config
from docclass.champion import decide
from docclass.evaluate import expected_calibration_error, fit_temperature, softmax_with_temperature
from docclass.models import build_baseline, get_vectorizer, unigram_vocab

TOY = {
    "Sports": ["team wins the football match", "striker scores goal in final", "tennis champion wins title"],
    "Business": ["stocks fall as oil price rises", "company profit beats forecast", "bank shares drop on market"],
    "World": ["president meets prime minister", "troops attack rebels in capital", "election results in country"],
    "Sci/Tech": ["new software update for computers", "nasa launches space probe", "internet browser security flaw"],
}
X = [t for v in TOY.values() for t in v] * 3
Y = [k for k, v in TOY.items() for _ in v] * 3


def test_baseline_fit_predict():
    model = build_baseline(min_df=1).fit(X, Y)
    p = model.predict_proba(["the striker scored a goal"])
    assert p.shape == (1, 4)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
    assert model.predict(["the striker scored a goal"])[0] == "Sports"
    assert get_vectorizer(model) is not None and "goal" in unigram_vocab(model)


def test_routing_covers_labels():
    assert set(config.ROUTING) == set(config.LABELS) | {config.UNKNOWN_LABEL}


def test_decide_prefers_best_eligible():
    c = {"baseline": {"val_macro_f1": 0.92, "latency_p95_ms": 1},
         "distilbert": {"val_macro_f1": 0.94, "latency_p95_ms": 40}}
    assert decide(c)[:2] == ("distilbert", "baseline")


def test_decide_rejects_slow_model():
    c = {"baseline": {"val_macro_f1": 0.92, "latency_p95_ms": 1},
         "distilbert": {"val_macro_f1": 0.94, "latency_p95_ms": 900}}
    champ, chal, reasons = decide(c, max_latency_p95_ms=300)
    assert champ == "baseline" and chal == "distilbert" and "p95" in reasons["distilbert"]


def test_decide_hardware_aware_budget_and_symmetry():
    c = {"baseline": {"val_macro_f1": 0.91, "latency_p95_ms": 2.0},
         "distilbert": {"val_macro_f1": 0.94, "latency_p95_ms": 80.0}}
    # 80ms vượt ngân sách GPU (50ms) dù thấp hơn ngân sách CPU (300ms)
    champ, _, reasons = decide(c, max_latency_p95_ms=300, max_latency_p95_ms_cuda=50,
                               devices={"baseline": "cpu", "distilbert": "cuda"},
                               train_rows={"baseline": 107640, "distilbert": 107640})
    assert champ == "baseline"
    assert "đối xứng" in reasons["data_symmetry"]


def test_temperature_scaling_reduces_ece_and_preserves_argmax():
    rng = np.random.default_rng(42)
    classes = config.LABELS
    raw_logits = rng.normal(0, 1.0, size=(200, 4))
    probs_true = softmax_with_temperature(raw_logits, 1.0)
    y_true = [classes[rng.choice(4, p=p)] for p in probs_true]
    overconfident_logits = raw_logits * 4.0  # phóng đại logits gây overconfidence
    p_before = softmax_with_temperature(overconfident_logits, 1.0)
    t_opt = fit_temperature(overconfident_logits, y_true, classes)
    p_after = softmax_with_temperature(overconfident_logits, t_opt)
    assert t_opt > 1.5
    assert np.array_equal(p_before.argmax(1), p_after.argmax(1))
    assert expected_calibration_error(y_true, p_after, classes) < expected_calibration_error(y_true, p_before, classes)


def test_select_stage_writes_champion(workspace):
    from docclass import champion
    from docclass.drift import save_reference
    for name, f1 in (("baseline", 0.90), ("distilbert", 0.93)):
        d = config.MODELS_DIR / name
        d.mkdir()
        (d / ("model.joblib" if name == "baseline" else "labels.json")).write_text("x")
        (d / "metadata.json").write_text(json.dumps({"model_name": name, "metrics": {
            "val_macro_f1": f1, "latency_p95_ms": 5.0}, "ood_threshold": 0.5}))
        save_reference({"name": name}, d / "reference_stats.json")
    info = champion.run(use_registry=False)
    assert info["champion"] == "distilbert" and info["challenger"] == "baseline"
    assert json.loads((config.MODELS_DIR / "champion.json").read_text())["champion"] == "distilbert"
    assert json.loads((config.MODELS_DIR / "reference_stats.json").read_text())["name"] == "distilbert"
    assert (config.REPORTS_DIR / "model_comparison.md").exists()


def test_challenger_is_second_best_of_three():
    c = {"baseline": {"val_macro_f1": 0.92, "latency_p95_ms": 1},
         "distilbert": {"val_macro_f1": 0.945, "latency_p95_ms": 20},
         "roberta": {"val_macro_f1": 0.949, "latency_p95_ms": 55}}
    assert decide(c)[:2] == ("roberta", "distilbert")
    c["roberta"]["latency_p95_ms"] = 900
    assert decide(c)[:2] == ("distilbert", "baseline")
