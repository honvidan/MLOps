"""Stage `train_baseline`: TF-IDF + Logistic Regression, đối xứng tập train với DistilBERT, log MLflow.

    python -m docclass.train_baseline                  # tham số ở mục `baseline` của params.yaml
    python -m docclass.train_baseline --sample 20000   # chạy nhanh (CI)
Kết quả: models/baseline/{model.joblib, metadata.json, reference_stats.json}, reports/metrics_baseline.json
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np

from docclass import config
from docclass.models import build_baseline, get_vectorizer
from docclass.params import load_params
from docclass.training import (
    eval_sets,
    evaluate_model,
    log_evaluation_artifacts,
    print_summary,
    save_model_metadata,
    setup_mlflow,
)

NAME = "baseline"


def log_sklearn_model(model):
    # skops chậm với từ điển TF-IDF lớn nên dùng cloudpickle; chỉ nạp model từ registry nội bộ.
    return mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle",
                                    pyfunc_predict_fn="predict_proba",
                                    code_paths=[str(Path(__file__).resolve().parent)])


def run(sample: int | None = None, models_dir: Path | None = None, log_model: bool = True) -> dict:
    params = load_params("baseline")
    eff_sample = sample if sample is not None else params.get("train_sample")
    if eff_sample == 0:
        eff_sample = None
    out = Path(models_dir or config.MODELS_DIR) / NAME
    train, val, test = eval_sets(eff_sample)
    model = build_baseline(**params)
    setup_mlflow()
    with mlflow.start_run(run_name=NAME) as run_:
        mlflow.set_tags({"model_family": "tfidf_logreg", "role": "baseline", "stage": "train"})
        t0 = time.time()
        model.fit(train["text"].tolist(), train["label"].tolist())
        train_time = time.time() - t0
        metrics, threshold, p_val, p_test = evaluate_model(model, val, test)
        metrics["train_time_s"] = train_time
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model = Path(tmpdir) / "model.joblib"
            joblib.dump(model, tmp_model)
            metrics["model_size_mb"] = tmp_model.stat().st_size / 1e6
        vec = get_vectorizer(model)
        mlflow.log_params({"model_type": NAME, "dataset": "ag_news", "train_rows": len(train),
                           "val_eval_rows": len(val), "test_eval_rows": len(test),
                           "tfidf_vocab_size": len(vec.vocabulary_), **params})
        mlflow.log_metrics(metrics)
        log_evaluation_artifacts(model.classes_, test, p_test)
        uri = log_sklearn_model(model).model_uri if log_model else None
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out / "model.joblib")
        meta = save_model_metadata(out, model, NAME, run_.info.run_id, uri, threshold, metrics, params, train, p_val)
    print_summary(NAME, metrics)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None, help="số bài train (0 = toàn bộ)")
    a = ap.parse_args()
    np.seterr(all="ignore")
    meta = run(sample=a.sample)
    print(json.dumps({k: meta[k] for k in ("model_name", "run_id", "ood_threshold")}, indent=2))


if __name__ == "__main__":
    main()
