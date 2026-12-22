"""Model validation (quality gate): champion phải đạt các ngưỡng này trước khi được deploy."""
import numpy as np
import pytest

from docclass.evaluate import classification_metrics, latency_ms
from docclass.fairness import counterfactual
from docclass.ood import evaluate_ood, load_ood_samples, predict_with_score
from docclass.params import load_params

MIN_ACCURACY = 0.85
MIN_CLASS_F1 = 0.80


@pytest.fixture(scope="module")
def test_proba(predictor, test_df):
    return predict_with_score(predictor.model, test_df["text"].tolist())[0]


@pytest.fixture(scope="module")
def test_score(predictor, test_df):
    """Điểm mà hệ thống thật sự so với ngưỡng OOD (xác suất cực đại hoặc Mahalanobis)."""
    return predict_with_score(predictor.model, test_df["text"].tolist())[1]


def test_accuracy_and_macro_f1(predictor, test_df, test_proba):
    m = classification_metrics(test_df["label"], test_proba, predictor.classes)
    assert m["accuracy"] >= MIN_ACCURACY
    assert m["macro_f1"] >= MIN_ACCURACY


def test_every_class_f1(predictor, test_df, test_proba):
    m = classification_metrics(test_df["label"], test_proba, predictor.classes)
    for c in ("world", "sports", "business", "sci_tech"):
        assert m[f"f1_{c}"] >= MIN_CLASS_F1, c


def test_probabilities_valid(test_proba):
    assert np.all(test_proba >= 0) and np.allclose(test_proba.sum(1), 1, atol=1e-6)


def test_ood_detection(predictor, test_df):
    r = evaluate_ood(predictor.model, test_df["text"].head(1000).tolist(), load_ood_samples(), predictor.ood)
    assert r["ood_auroc"] >= 0.8
    assert r["ood_detection_rate"] >= 0.5
    assert r["in_domain_rejection_rate"] <= 0.12


def test_selective_accuracy_higher_than_overall(predictor, test_df, test_proba, test_score):
    m = classification_metrics(test_df["label"], test_proba, predictor.classes, predictor.ood.threshold, test_score)
    assert m["selective_accuracy"] > m["accuracy"]
    assert m["coverage"] >= 0.85


def test_latency(predictor, test_df):
    lat = latency_ms(predictor.model, test_df["text"].tolist(), repeats=30)
    assert lat["latency_p95_ms"] < load_params("select").get("max_latency_p95_ms", 300)


def test_directional_examples(predictor, clear_examples):
    preds = predictor.predict(list(clear_examples.values()))
    for (label, _), p in zip(clear_examples.items(), preds):
        assert p["label"] == label, (label, p)


@pytest.mark.parametrize("transform", [str.upper, lambda t: "  " + t.replace(" ", "   ") + "  ",
                                       lambda t: t + " Contact: editor@news.com, +1 555 123 4567"])
def test_invariance(predictor, clear_examples, transform):
    texts = list(clear_examples.values())
    base = [p["predicted_class"] for p in predictor.predict(texts)]
    new = [p["predicted_class"] for p in predictor.predict([transform(t) for t in texts])]
    assert base == new


def test_counterfactual_gender_and_region(predictor, test_df):
    texts = test_df["text"].tolist()
    assert counterfactual(predictor, texts, "gender")["flip_rate"] < 0.05
    assert counterfactual(predictor, texts, "region")["flip_rate"] < 0.10


def test_metadata_consistent(predictor):
    meta = predictor.metadata
    assert set(meta["labels"]) == set(predictor.classes)
    assert 0.2 < meta["ood_threshold"] < 0.95
