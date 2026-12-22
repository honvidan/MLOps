"""Stage `train_distilbert`: fine-tune DistilBERT (`train_roberta` dùng chung code này), log MLflow
(Head+Tail truncation + Temperature Scaling).

    python -m docclass.train_distilbert                      # tham số ở mục `distilbert` của params.yaml
    python -m docclass.train_distilbert --train-sample 0 --epochs 2 --batch-size 32   # GPU, toàn bộ dữ liệu
    python -m docclass.train_distilbert --pretrained DIR      # dùng model đã fine-tune sẵn (vd. từ Colab), không train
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
from docclass.transformer import TransformerClassifier, fine_tune, log_pyfunc_model

NAME = "distilbert"


def checkpoint_name(params: dict) -> str:
    """Tên kiến trúc để lọc trên MLflow, vd. `roberta-base` (thư mục model vẫn là `models/distilbert`)."""
    return Path(str(params.get("checkpoint", NAME))).name


def _dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def run(overrides: dict | None = None, models_dir: Path | None = None, log_model: bool = True,
        pretrained: Path | None = None, name: str = NAME) -> dict:
    """`name`: mục trong params.yaml, cũng là thư mục trong models/ (`distilbert` hoặc `roberta`).
    `pretrained`: thư mục model đã fine-tune trên cùng tập train; bỏ qua bước train, vẫn hiệu chỉnh và chấm lại."""
    params = {**load_params(name), **{k: v for k, v in (overrides or {}).items() if v is not None}}
    if params.get("train_sample") == 0:
        params["train_sample"] = None
    out = Path(models_dir or config.MODELS_DIR) / name
    train, val, test = eval_sets(params.get("train_sample"))
    classes = list(config.LABELS)
    setup_mlflow()
    with mlflow.start_run(run_name=name) as run_:
        mlflow.set_tags({"model_family": checkpoint_name(params), "role": "main", "stage": "train"})
        mlflow.log_params({"model_type": name, "dataset": "ag_news", "train_rows": len(train),
                           "val_eval_rows": len(val), "test_eval_rows": len(test), **params})
        t0 = time.time()
        if pretrained:
            device = params.get("device", "auto")
            clf = TransformerClassifier.load(Path(pretrained), device=device)
            if list(clf.classes_) != classes:
                raise ValueError(f"Nhãn của {pretrained} là {list(clf.classes_)}, cần {classes}")
            mlflow.set_tag("pretrained_from", str(pretrained))
        else:
            clf = fine_tune(
                train["text"].tolist(), train["label"].tolist(), classes,
                val_texts=val["text"].tolist(), val_labels=val["label"].tolist(),
                **params,
            )
        train_time = None if pretrained else time.time() - t0
        cal_metrics = {}
        if params.get("calibrate_temperature", True) and len(val) > 0:
            cal_metrics = clf.calibrate(val["text"].tolist(), val["label"].tolist())
        if params.get("ood_method") == "mahalanobis":
            clf.fit_ood(train["text"].tolist(), train["label"].tolist(), val["text"].tolist(),
                        load_params("eval").get("ood_target_coverage", config.OOD_TARGET_COVERAGE))
        else:
            clf.ood_scorer = None
        mlflow.log_param("resolved_device", clf.device)
        metrics, threshold, p_val, p_test = evaluate_model(clf, val, test, latency_repeats=30)
        metrics.update(cal_metrics)
        if train_time is not None:
            metrics["train_time_s"] = train_time
        if out.exists():
            shutil.rmtree(out)
        clf.save(out)
        metrics["model_size_mb"] = _dir_size_mb(out)
        mlflow.log_metrics(metrics)
        log_evaluation_artifacts(clf.classes_, test, p_test)
        uri = log_pyfunc_model(out).model_uri if log_model else None
        meta = save_model_metadata(out, clf, name, run_.info.run_id, uri, threshold, metrics, params, train, p_val,
                                   extra={"base_checkpoint": checkpoint_name(params), "device": clf.device,
                                          "temperature": clf.temperature})
    print_summary(name, metrics)
    return meta


def main(name: str = NAME) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sample", type=int, default=None, help="0 = toàn bộ train")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--max-length", type=int)
    ap.add_argument("--checkpoint")
    ap.add_argument("--device")
    ap.add_argument("--pretrained", type=Path, help="thư mục model đã fine-tune, bỏ qua bước train")
    a = vars(ap.parse_args())
    pretrained = a.pop("pretrained")
    meta = run(overrides=a, pretrained=pretrained, name=name)
    print(json.dumps({k: meta[k] for k in ("model_name", "run_id", "ood_threshold", "device", "temperature")},
                     indent=2))


if __name__ == "__main__":
    main()
