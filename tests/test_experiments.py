"""Thí nghiệm chọn cấu hình và biểu đồ đánh giá: chạy được, chọn theo val, sinh đủ file."""
import json

import numpy as np
import pytest

from docclass import experiments, figures
from docclass.data import stratified_sample


@pytest.fixture(scope="module")
def small_rows(dataset, tmp_path_factory):
    train, val, test = dataset
    train = stratified_sample(train, 1500)
    val, test = stratified_sample(val, 400), stratified_sample(test, 400)
    rows = [experiments.run_one(n, {**p, "max_iter": 200}, train, val, test, "config")
            for n, p in experiments.CONFIGS[:3]]
    rows.append({**rows[-1], "group": "learning_curve", "name": "1.500 bài"})
    rows.append({**rows[0], "group": "learning_curve", "name": "500 bài", "train_rows": 500})
    for r in rows:
        r.update(val_rows=len(val), test_rows=len(test))
    return rows


def test_run_metrics_in_range(small_rows):
    for r in small_rows:
        assert 0.25 < r["val_macro_f1"] <= 1 and 0.25 < r["test_macro_f1"] <= 1
        assert 0 <= r["test_ece"] <= 1 and r["n_features"] > 0


def test_report_picks_best_by_validation(small_rows, tmp_path):
    md = experiments.write_report(small_rows, tmp_path).read_text()
    best = max((r for r in small_rows if r["group"] == "config"), key=lambda r: r["val_macro_f1"])
    assert f"**{best['name']}**" in md
    assert len(json.loads((tmp_path / "experiments.json").read_text())) == len(small_rows)


def test_figures_written(small_rows, tmp_path):
    reported = [
        {"key": "baseline", "train_rows": 8000, "device": "cpu", "test_macro_f1": 0.89, "test_ece": 0.02,
         "ood_auroc": 0.95},
        {"key": "distilbert", "train_rows": 8000, "device": "cpu", "test_macro_f1": 0.91, "test_ece": 0.01,
         "ood_auroc": 0.88},
    ]
    rng = np.random.default_rng(0)
    classes = np.array(["Business", "Sci/Tech", "Sports", "World"])
    y = rng.choice(classes, 400)
    proba = rng.dirichlet(np.ones(4), 400)
    proba[np.arange(400), np.searchsorted(classes, y)] += 1.0
    proba /= proba.sum(1, keepdims=True)
    preds = {"baseline": (y, proba, classes)}
    paths = [
        figures.plot_experiments(small_rows, tmp_path),
        figures.plot_learning_curve(small_rows, reported, tmp_path),
        figures.plot_model_comparison(reported, tmp_path),
        figures.plot_confusion("baseline", y, proba, classes, tmp_path),
        figures.plot_reliability(preds, tmp_path),
        figures.plot_coverage(preds, {"baseline": 0.5}, tmp_path),
        figures.plot_ood({"baseline": {"s_in": rng.uniform(0.5, 1, 300), "s_out": rng.uniform(0, 0.8, 40),
                                       "flag_out": rng.random(40) < 0.6,
                                       "groups": [f"{i % 4 + 1}. nhóm" for i in range(40)]}}, tmp_path),
    ]
    for p in paths:
        assert p.exists() and p.stat().st_size > 5_000
    ood = {"baseline": {"s_in": rng.uniform(0.5, 1, 300), "s_out": rng.uniform(0, 0.8, 40),
                        "flag_out": rng.random(40) < 0.6, "groups": [f"{i % 4 + 1}. nhóm" for i in range(40)]}}
    summary = json.loads(figures.write_summary(preds, {"baseline": 0.5}, ood, tmp_path).read_text())
    rows = summary["confusion"]["baseline"]["row_pct"]
    assert all(abs(sum(r) - 1) < 1e-9 for r in rows)
    assert 0 < summary["coverage"]["baseline"]["coverage_at_threshold"] <= 1
    assert sum(g["n"] for g in summary["ood"]["baseline"]["groups"].values()) == 40


def test_ood_groups_match_benchmark():
    from docclass.ood import load_ood_samples

    groups = figures.load_ood_groups()
    assert [t for _, t in groups] == load_ood_samples()
    assert len({g for g, _ in groups}) == 8 and all(g[0].isdigit() for g, _ in groups)
