"""Stage `train_distilbert`: fine-tune DistilBERT (Head+Tail truncation + Temperature Scaling), log MLflow.

    python -m docclass.train_distilbert                      # tham số ở mục `distilbert` của params.yaml
    python -m docclass.train_distilbert --train-sample 0 --epochs 2 --batch-size 32   # GPU, toàn bộ dữ liệu
Kết quả: models/distilbert/ (checkpoint HF + labels.json + metadata.json + reference_stats.json),
         reports/metrics_distilbert.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import mlflow

from docclass import config
from docclass.params import load_params
from docclass.training import (
    eval_sets,
    evaluate_model,
    log_evaluation_artifacts,
    print_summary,
    save_model_metadata,
    setup_mlflow,
)
from docclass.transformer import fine_tune, log_pyfunc_model

NAME = "distilbert"


def _dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def run(overrides: dict | None = None, models_dir: Path | None = None, log_model: bool = True) -> dict:
    params = {**load_params("distilbert"), **{k: v for k, v in (overrides or {}).items() if v is not None}}
    if params.get("train_sample") == 0:
        params["train_sample"] = None
    out = Path(models_dir or config.MODELS_DIR) / NAME
    train, val, test = eval_sets(params.get("train_sample"))
    classes = list(config.LABELS)
    setup_mlflow()
    with mlflow.start_run(run_name=NAME) as run_:
        mlflow.set_tags({"model_family": "distilbert", "role": "main", "stage": "train"})
        mlflow.log_params({"model_type": NAME, "dataset": "ag_news", "train_rows": len(train),
                           "val_eval_rows": len(val), "test_eval_rows": len(test), **params})
        t0 = time.time()
        clf = fine_tune(
            train["text"].tolist(), train["label"].tolist(), classes,
            val_texts=val["text"].tolist(), val_labels=val["label"].tolist(),
            **params,
        )
        train_time = time.time() - t0
        cal_metrics = {}
        if params.get("calibrate_temperature", True) and len(val) > 0:
            cal_metrics = clf.calibrate(val["text"].tolist(), val["label"].tolist())
        mlflow.log_param("resolved_device", clf.device)
        metrics, threshold, p_val, p_test = evaluate_model(clf, val, test, latency_repeats=30)
        metrics.update(cal_metrics)
        metrics["train_time_s"] = train_time
        if out.exists():
            shutil.rmtree(out)
        clf.save(out)
        metrics["model_size_mb"] = _dir_size_mb(out)
        mlflow.log_metrics(metrics)
        log_evaluation_artifacts(clf.classes_, test, p_test)
        uri = log_pyfunc_model(out).model_uri if log_model else None
        meta = save_model_metadata(out, clf, NAME, run_.info.run_id, uri, threshold, metrics, params, train, p_val,
                                   extra={"device": clf.device, "temperature": clf.temperature})
    print_summary(NAME, metrics)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sample", type=int, default=None, help="0 = toàn bộ train")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--max-length", type=int)
    ap.add_argument("--checkpoint")
    ap.add_argument("--device")
    a = vars(ap.parse_args())
    meta = run(overrides=a)
    print(json.dumps({k: meta[k] for k in ("model_name", "run_id", "ood_threshold", "device", "temperature")},
                     indent=2))


if __name__ == "__main__":
    main()
