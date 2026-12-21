"""Thí nghiệm chọn cấu hình baseline và learning curve, log từng run vào MLflow.

    python -m docclass.experiments                 # 9 cấu hình + learning curve, dữ liệu đầy đủ
    python -m docclass.experiments --sample 20000  # chạy thử nhanh trên tập con

Mọi run học trên cùng tập train, chọn cấu hình theo `val_macro_f1` (không nhìn test), rồi mới
báo cáo test để tránh chọn model theo tập test. Kết quả: `reports/experiments.json`,
`reports/experiments.md`; biểu đồ vẽ bằng `python -m docclass.figures`.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from docclass import config
from docclass.data import load_dataset, stratified_sample
from docclass.evaluate import classification_metrics
from docclass.models import build_baseline

log = logging.getLogger(__name__)

EXPERIMENT = f"{config.MLFLOW_EXPERIMENT}-experiments"

# (tên, tham số). Cấu hình đang dùng trong params.yaml là "1-2gram 300k C=8".
CONFIGS: list[tuple[str, dict]] = [
    ("1gram C=1", {"ngram_max": 1, "max_features": 300_000, "C": 1.0}),
    ("1gram C=4", {"ngram_max": 1, "max_features": 300_000, "C": 4.0}),
    ("1gram C=8", {"ngram_max": 1, "max_features": 300_000, "C": 8.0}),
    ("1-2gram 100k C=8", {"ngram_max": 2, "max_features": 100_000, "C": 8.0}),
    ("1-2gram 300k C=1", {"ngram_max": 2, "max_features": 300_000, "C": 1.0}),
    ("1-2gram 300k C=4", {"ngram_max": 2, "max_features": 300_000, "C": 4.0}),
    ("1-2gram 300k C=8", {"ngram_max": 2, "max_features": 300_000, "C": 8.0}),
    ("1-2gram 300k C=16", {"ngram_max": 2, "max_features": 300_000, "C": 16.0}),
    ("1-3gram 500k C=8", {"ngram_max": 3, "max_features": 500_000, "C": 8.0}),
]
LEARNING_CURVE_SIZES = [2_000, 8_000, 20_000, 50_000]


def run_one(name: str, params: dict, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
            group: str) -> dict:
    model = build_baseline(**params)
    t0 = time.perf_counter()
    model.fit(train["text"].tolist(), train["label"].tolist())
    train_time = time.perf_counter() - t0
    classes = model.classes_
    p_val = np.asarray(model.predict_proba(val["text"].tolist()))
    p_test = np.asarray(model.predict_proba(test["text"].tolist()))
    mv = classification_metrics(val["label"], p_val, classes)
    mt = classification_metrics(test["label"], p_test, classes)
    row = {
        "group": group, "name": name, **params, "train_rows": len(train),
        "n_features": len(model.named_steps["tfidf"].vocabulary_),
        "val_macro_f1": mv["macro_f1"], "val_ece": mv["ece"],
        "test_accuracy": mt["accuracy"], "test_macro_f1": mt["macro_f1"], "test_ece": mt["ece"],
        "train_time_s": train_time,
    }
    with mlflow.start_run(run_name=f"{group}: {name}"):
        mlflow.set_tags({"group": group, "model": "baseline"})
        mlflow.log_params({**params, "train_rows": len(train)})
        mlflow.log_metrics({k: v for k, v in row.items()
                            if k.startswith(("val_", "test_")) or k in ("train_time_s", "n_features")})
    log.info("[%s] %s: val_f1=%.4f test_f1=%.4f ece=%.4f %.0fs", group, name, row["val_macro_f1"],
             row["test_macro_f1"], row["test_ece"], train_time)
    return row


def write_report(rows: list[dict], out_dir: Path) -> Path:
    df = pd.DataFrame(rows)
    sweep = df[df.group == "config"]
    best = sweep.loc[sweep.val_macro_f1.idxmax()]
    cols = ["name", "n_features", "val_macro_f1", "test_macro_f1", "test_accuracy", "test_ece", "train_time_s"]

    def table(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
        body = ""
        for _, r in d.iterrows():
            cells = [f"**{r['name']}**" if r["name"] == best["name"] and r.group == "config" else r["name"],
                     f"{int(r.n_features):,}"] + [f"{r[c]:.4f}" for c in cols[2:6]] + [f"{r.train_time_s:.0f}"]
            body += "| " + " | ".join(cells) + " |\n"
        return head + body

    lc = df[df.group == "learning_curve"].sort_values("train_rows")
    md = (
        "# Thí nghiệm baseline (TF-IDF + Logistic Regression)\n\n"
        f"Sinh bởi `python -m docclass.experiments`. Train {int(sweep.train_rows.iloc[0]):,} bài, "
        f"val {int(rows[0]['val_rows']):,} bài, test {int(rows[0]['test_rows']):,} bài. "
        "Chọn theo `val_macro_f1`; test chỉ để báo cáo. Mọi run có trong MLflow, "
        f"experiment `{EXPERIMENT}`.\n\n"
        f"## 1. Chọn cấu hình ({len(sweep)} run)\n\n{table(sweep)}\n"
        f"Cấu hình tốt nhất theo val: **{best['name']}** (val {best.val_macro_f1:.4f}, "
        f"test {best.test_macro_f1:.4f}).\n\n"
        f"## 2. Learning curve (cấu hình 1-2gram 300k C=8)\n\n{table(lc)}\n"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "experiments.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    path = out_dir / "experiments.md"
    path.write_text(md)
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=int, default=None, help="Lấy tập con train (phân tầng) để chạy nhanh")
    ap.add_argument("--out", type=Path, default=config.REPORTS_DIR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    train, val, test = load_dataset()
    if args.sample:
        train = stratified_sample(train, args.sample, seed=config.RANDOM_STATE)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    rows = [run_one(n, p, train, val, test, "config") for n, p in CONFIGS]
    chosen = dict(CONFIGS)["1-2gram 300k C=8"]
    full = next(r for r in rows if r["name"] == "1-2gram 300k C=8")
    for n in [s for s in LEARNING_CURVE_SIZES if s < len(train)]:
        sub = stratified_sample(train, n, seed=config.RANDOM_STATE)
        rows.append(run_one(f"{n:,} bài", chosen, sub, val, test, "learning_curve"))
    rows.append({**full, "group": "learning_curve", "name": f"{len(train):,} bài"})
    for r in rows:
        r.update(val_rows=len(val), test_rows=len(test))
    print(write_report(rows, args.out))


if __name__ == "__main__":
    main()
