"""Learning curve của DistilBERT và RoBERTa: train cùng cấu hình `params.yaml` trên nhiều cỡ dữ liệu.

    python -m docclass.learning_curve --model roberta --rows 8000

Dùng đúng `fine_tune` và cùng tập con phân tầng (seed 42) với learning curve của baseline trong `experiments.py`,
nên ba đường chỉ khác nhau ở model. Kết quả: `reports/learning_curve/<model>_<số bài>.json`.
Chạy đủ 2 model x 4 cỡ: workflow `learning_curve.yml`. Điểm 107.640 bài lấy từ `reports/reported_runs.json`.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from docclass import config
from docclass.data import load_dataset, stratified_sample
from docclass.evaluate import classification_metrics
from docclass.experiments import LEARNING_CURVE_SIZES
from docclass.params import load_params


def run(model: str, rows: int, out_dir: Path, checkpoint: str | None = None) -> dict:
    from docclass.transformer import fine_tune

    params = {k: v for k, v in load_params(model).items() if k != "train_sample"}
    if checkpoint:
        params["checkpoint"] = checkpoint
    train, val, test = load_dataset()
    sub = stratified_sample(train, rows, seed=config.RANDOM_STATE)
    t0 = time.time()
    clf = fine_tune(sub["text"].tolist(), sub["label"].tolist(), config.LABELS,
                    val_texts=val["text"].tolist(), val_labels=val["label"].tolist(), **params)
    train_time = time.time() - t0
    m = {split: classification_metrics(df["label"], np.asarray(clf.predict_proba(df["text"].tolist())), clf.classes_)
         for split, df in (("val", val), ("test", test))}
    row = {"model": model, "train_rows": len(sub), "epochs": params["epochs"], "batch_size": params["batch_size"],
           "lr": params["lr"], "device": clf.device, "seed": config.RANDOM_STATE,
           "val_macro_f1": m["val"]["macro_f1"], "test_accuracy": m["test"]["accuracy"],
           "test_macro_f1": m["test"]["macro_f1"], "train_time_s": round(train_time, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{model}_{rows}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=["distilbert", "roberta"], required=True)
    ap.add_argument("--rows", type=int, choices=LEARNING_CURVE_SIZES, required=True)
    ap.add_argument("--checkpoint", default=None, help="Thay checkpoint, chỉ để chạy thử")
    ap.add_argument("--out", type=Path, default=config.REPORTS_DIR / "learning_curve")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    print(json.dumps(run(a.model, a.rows, a.out, a.checkpoint)))


if __name__ == "__main__":
    main()
