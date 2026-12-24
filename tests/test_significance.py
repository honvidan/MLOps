"""Kiểm định cặp giữa hai model: McNemar, coverage, gần trùng."""
import numpy as np
import pytest

from docclass import config, significance


def test_mcnemar_counts_and_exact_p():
    r = significance.mcnemar([1] * 5 + [0] + [1] * 4 + [0], [0] * 5 + [1] + [1] * 4 + [0])
    assert (r["only_a"], r["only_b"], r["both_correct"], r["both_wrong"]) == (5, 1, 4, 1)
    assert r["p_value"] == pytest.approx(2 * 7 / 64)      # 2 * P(X >= 5), X ~ B(6, 1/2)


def test_mcnemar_identical_models():
    assert significance.mcnemar([1, 0, 1], [1, 0, 1])["p_value"] == 1.0


def test_accuracy_at_coverage_keeps_most_confident():
    ok, conf = [1, 0, 1, 0], [0.9, 0.2, 0.8, 0.3]
    assert significance.accuracy_at_coverage(ok, conf, 0.5) == 1.0
    assert significance.accuracy_at_coverage(ok, conf, 1.0) == 0.5


def test_nearest_train_similarity_finds_reworded_copy():
    train = ["Dell exits the low end consumer PC market in China", "Oil prices rise again on supply fears"]
    sim = significance.nearest_train_similarity(train, [train[0] + " on Monday", "Tennis star wins the open title"])
    assert sim[0] > 0.7 and sim[1] < 0.3


def test_compare_and_report(tmp_path):
    rng = np.random.default_rng(0)
    y = np.array(config.LABELS)[np.arange(200) % 4]
    good = np.eye(4)[np.arange(200) % 4] * 0.9 + 0.025
    bad = good.copy()
    bad[:40] = np.roll(bad[:40], 1, axis=1)
    res = significance.compare(y, {"roberta": good, "distilbert": bad}, rng.random(200))
    assert res["all"]["mcnemar"]["only_a"] == 40 and res["all"]["mcnemar"]["p_value"] < 1e-6
    lo, hi = res["all"]["macro_f1_diff_ci95"]
    assert 0 < lo < res["all"]["roberta_macro_f1"] - res["all"]["distilbert_macro_f1"] < hi
    assert "p = 0,0000" in significance.write_report(res, tmp_path).read_text(encoding="utf-8")
