"""So sánh cặp RoBERTa và DistilBERT trên đúng 7.600 bài test, không cần model hay GPU.

    python -m docclass.significance      # khoảng 1 phút -> reports/significance.json, reports/significance.md

Đọc xác suất đã lưu ở `reports/predictions/<model>.npz` (cột theo thứ tự `config.LABELS`, dòng theo `test.csv`):
- McNemar (nhị thức chính xác) trên những bài chỉ một model đoán đúng, bootstrap cặp cho hiệu macro-F1.
- Độ chính xác ở cùng tỉ lệ tự động, cùng cách chấm điểm (xác suất cực đại) cho cả hai model.
- Bài test gần trùng bài train (cosine TF-IDF): đếm, và chấm lại sau khi bỏ chúng.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

from docclass import config

PAIR = ("roberta", "distilbert")
COVERAGES = (0.80, 0.90, 0.95, 1.0)
NEAR_DUP = (0.9, 0.8, 0.7)


def mcnemar(ok_a, ok_b) -> dict:
    """Kiểm định McNemar hai phía, bản nhị thức chính xác."""
    ok_a, ok_b = np.asarray(ok_a, bool), np.asarray(ok_b, bool)
    a, b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    return {"both_correct": int((ok_a & ok_b).sum()), "only_a": a, "only_b": b,
            "both_wrong": int((~ok_a & ~ok_b).sum()),
            "p_value": float(binomtest(a, a + b).pvalue) if a + b else 1.0}


def bootstrap_f1_diff(y, pred_a, pred_b, n: int = 1000, seed: int = config.RANDOM_STATE) -> tuple[float, float]:
    """Khoảng 95% của macro-F1(a) - macro-F1(b), lấy mẫu lại theo bài (cùng bài cho cả hai model)."""
    labels = np.unique(y)
    y, a, b = (np.searchsorted(labels, v) for v in (y, pred_a, pred_b))
    k, rng = len(labels), np.random.default_rng(seed)

    def f1(t, p):
        cm = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
        return (2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean()
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1(y[i], a[i]) - f1(y[i], b[i]))
    return tuple(float(v) for v in np.quantile(diffs, [0.025, 0.975]))


def accuracy_at_coverage(correct, confidence, coverage: float) -> float:
    """Độ chính xác trên `coverage` phần bài có độ tự tin cao nhất."""
    order = np.argsort(-np.asarray(confidence), kind="stable")
    return float(np.asarray(correct)[order][:max(int(round(coverage * len(order))), 1)].mean())


def nearest_train_similarity(train_texts, test_texts, batch: int = 200) -> np.ndarray:
    """Cosine TF-IDF (1-2 gram) lớn nhất từ mỗi bài test tới tập train."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32)
    ref = vec.fit_transform(train_texts).T.tocsr()
    q = vec.transform(test_texts).tocsr()
    return np.concatenate([(q[i:i + batch] @ ref).max(axis=1).toarray().ravel()
                           for i in range(0, q.shape[0], batch)])


def compare(y, proba: dict[str, np.ndarray], similarity=None, pair: tuple[str, str] = PAIR) -> dict:
    y, labels = np.asarray(y), np.asarray(config.LABELS)
    pred = {n: labels[proba[n].argmax(1)] for n in pair}
    ok = {n: pred[n] == y for n in pair}

    def scores(mask) -> dict:
        return {"rows": int(mask.sum()),
                **{f"{n}_accuracy": float(ok[n][mask].mean()) for n in pair},
                **{f"{n}_macro_f1": float(f1_score(y[mask], pred[n][mask], average="macro")) for n in pair},
                "mcnemar": mcnemar(ok[pair[0]][mask], ok[pair[1]][mask])}
    out = {"pair": list(pair), "all": scores(np.ones(len(y), bool))}
    out["all"]["macro_f1_diff_ci95"] = bootstrap_f1_diff(y, pred[pair[0]], pred[pair[1]])
    out["accuracy_at_coverage"] = {f"{c:.2f}": {n: accuracy_at_coverage(ok[n], proba[n].max(1), c) for n in pair}
                                   for c in COVERAGES}
    if similarity is not None:
        out["near_duplicates"] = {f"{t:.1f}": {"rows": int((similarity >= t).sum()),
                                               "share": float((similarity >= t).mean()),
                                               "without_them": scores(similarity < t)} for t in NEAR_DUP}
    return out


def _n(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def write_report(res: dict, out_dir: Path) -> Path:
    a, b = res["pair"]
    m, (lo, hi) = res["all"]["mcnemar"], res["all"]["macro_f1_diff_ci95"]
    lines = [f"# Kiểm định cặp: {a} và {b}", "",
             "Sinh bởi `python -m docclass.significance` từ xác suất lưu ở `reports/predictions/`.", "",
             f"## McNemar trên {res['all']['rows']} bài test", "",
             f"| | {b} đúng | {b} sai |", "|---|---|---|",
             f"| **{a} đúng** | {m['both_correct']} | {m['only_a']} |",
             f"| **{a} sai** | {m['only_b']} | {m['both_wrong']} |", "",
             f"p = {_n(m['p_value'])} (nhị thức chính xác, hai phía). Hiệu macro-F1 = "
             f"{_n(res['all'][f'{a}_macro_f1'] - res['all'][f'{b}_macro_f1'])}, "
             f"khoảng 95% (bootstrap cặp): {_n(lo)} đến {_n(hi)}.", "",
             "## Độ chính xác ở cùng tỉ lệ tự động (cùng chấm bằng xác suất cực đại)", "",
             f"| Coverage | {a} | {b} |", "|---|---|---|"]
    lines += [f"| {float(c):.0%} | {_n(v[a])} | {_n(v[b])} |" for c, v in res["accuracy_at_coverage"].items()]
    if "near_duplicates" in res:
        lines += ["", "## Bài test gần trùng bài train (cosine TF-IDF 1-2 gram)", "",
                  f"| Ngưỡng | Số bài gần trùng | Tỉ lệ | F1 {a} khi bỏ chúng | F1 {b} khi bỏ chúng | p McNemar |",
                  "|---|---|---|---|---|---|"]
        for t, d in res["near_duplicates"].items():
            w = d["without_them"]
            lines.append(f"| ≥ {t.replace('.', ',')} | {d['rows']} | {_n(100 * d['share'], 1)}% | "
                         f"{_n(w[f'{a}_macro_f1'])} | {_n(w[f'{b}_macro_f1'])} | {_n(w['mcnemar']['p_value'])} |")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "significance.json").write_text(json.dumps(res, indent=2) + "\n")
    path = out_dir / "significance.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    from docclass.data import load_dataset

    train, _, test = load_dataset()
    proba = {}
    for n in PAIR:
        with np.load(config.REPORTS_DIR / "predictions" / f"{n}.npz") as z:
            proba[n] = z["p_test"]
        if proba[n].shape != (len(test), len(config.LABELS)):
            raise ValueError(f"predictions/{n}.npz có {proba[n].shape}, tập test có {len(test)} bài")
    sim = nearest_train_similarity(train["text"], test["text"])
    path = write_report(compare(pd.Series(test["label"]).to_numpy(), proba, sim), config.REPORTS_DIR)
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
