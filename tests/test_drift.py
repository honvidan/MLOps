"""Unit test: chỉ số drift văn bản."""
import numpy as np

from docclass.drift import build_reference, compute_drift, js_divergence, psi

TEXTS = [f"stocks and oil prices moved in market session {i}" for i in range(100)] + \
        [f"the team won the football match number {i}" for i in range(100)]
LABELS = ["Business"] * 100 + ["Sports"] * 100
VOCAB = {w for t in TEXTS for w in t.split()}


def test_psi_and_js_basic():
    assert psi([0.5, 0.5], [0.5, 0.5]) < 1e-9
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.3
    assert js_divergence([1, 0], [1, 0]) < 1e-6
    assert 0.9 < js_divergence([1, 0], [0, 1]) <= 1.0


def test_no_drift_on_same_distribution():
    ref = build_reference(TEXTS, LABELS, np.full(200, 0.9), VOCAB)
    d = compute_drift(ref, TEXTS, LABELS, [0.9] * 200, [0.0] * 200)
    assert d["length_psi"] < 0.05 and d["vocab_js"] < 0.01 and d["label_psi"] < 0.01


def test_detects_shift():
    ref = build_reference(TEXTS, LABELS, np.full(200, 0.9), VOCAB)
    new = ["preheat the oven whisk eggs sugar flour butter and bake for a long long time today"] * 150
    d = compute_drift(ref, new, ["Sports"] * 150, [0.45] * 150, [0.9] * 150)
    assert d["vocab_js"] > 0.3
    assert d["length_psi"] > 0.25
    assert d["label_psi"] > 0.25
    assert d["confidence_psi"] > 0.25
    assert d["oov_rate_delta"] > 0.5
