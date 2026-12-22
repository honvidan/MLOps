"""Phần dùng chung cho 2 stage train (baseline, DistilBERT) và retrain:
đánh giá trên cùng tập val/test, chọn ngưỡng OOD không giám sát, log MLflow, lưu metadata + thống kê drift."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from docclass import config
from docclass.data import load_dataset, stratified_sample
from docclass.drift import build_reference, save_reference
from docclass.evaluate import classification_metrics, latency_context, latency_ms, report
from docclass.models import unigram_vocab
from docclass.ood import OODDetector, choose_threshold, evaluate_ood, load_ood_samples, predict_with_score
from docclass.params import load_params


def eval_sets(train_sample: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, val_eval, test_eval). Cùng seed phân tầng -> 2 model cùng `train_sample` học đúng cùng tập bài."""
    e = load_params("eval")
    train, val, test = load_dataset()
    if train_sample:
        train = stratified_sample(train, train_sample, seed=config.RANDOM_STATE)
    return (
        train,
        stratified_sample(val, e.get("val_sample"), seed=config.RANDOM_STATE),
        stratified_sample(test, e.get("test_sample"), seed=config.RANDOM_STATE),
    )


def evaluate_model(model, val: pd.DataFrame, test: pd.DataFrame,
                   latency_repeats: int = 50) -> tuple[dict, float, np.ndarray, np.ndarray]:
    """Metric val + test, ngưỡng OOD chọn không giám sát trên ID val, kiểm định độc lập trên OOD benchmark."""
    coverage = load_params("eval").get("ood_target_coverage", config.OOD_TARGET_COVERAGE)
    classes = model.classes_
    p_val, s_val = predict_with_score(model, val["text"].tolist())
    threshold = choose_threshold(s_val, coverage)
    p_test, s_test = predict_with_score(model, test["text"].tolist())
    m = {f"val_{k}": v for k, v in classification_metrics(val["label"], p_val, classes).items()
         if k in ("accuracy", "macro_f1", "ece", "log_loss")}
    m_test = classification_metrics(test["label"], p_test, classes, threshold, s_test)
    m.update({f"test_{k}": v for k, v in m_test.items()})
    det = OODDetector(threshold=threshold, vocabulary=unigram_vocab(model))
    in_dom = test["text"].sample(min(1000, len(test)), random_state=0).tolist()
    m.update(evaluate_ood(model, in_dom, load_ood_samples(), det))
    m.update(latency_ms(model, test["text"].tolist(), repeats=latency_repeats))
    m["ood_threshold"] = threshold
    m["temperature"] = float(getattr(model, "temperature", 1.0))
    return m, threshold, p_val, p_test


def log_evaluation_artifacts(classes, test: pd.DataFrame, p_test: np.ndarray) -> None:
    rep_txt, cm = report(test["label"], p_test, classes)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "classification_report.txt").write_text(rep_txt)
        Path(tmp, "confusion_matrix.json").write_text(
            json.dumps({"labels": list(map(str, classes)), "matrix": cm}, indent=2))
        mlflow.log_artifacts(tmp, artifact_path="evaluation")


def setup_mlflow() -> None:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)


def save_model_metadata(model_dir: Path, model, name: str, run_id: str | None, model_uri: str | None,
                        threshold: float, metrics: dict, params: dict, train: pd.DataFrame, p_val: np.ndarray,
                        extra: dict | None = None, write_report: bool = True,
                        ref_df: pd.DataFrame | None = None,
                        ref_confidences: np.ndarray | None = None) -> dict:
    """metadata.json + reference_stats.json (cho drift) cạnh model & trên MLflow; metrics_<name>.json cho DVC."""
    model_dir.mkdir(parents=True, exist_ok=True)
    hw = latency_context(model)
    meta = {
        "model_name": name,
        "version": (extra or {}).get("version", "local"),
        "run_id": run_id,
        "model_uri": model_uri,
        "ood_threshold": threshold,
        "ood_protocol": "unsupervised_id_val_quantile_zero_shot_ood_eval",
        "ood_method": "mahalanobis" if getattr(model, "ood_scorer", None) is not None else "max_proba",
        "temperature": float(getattr(model, "temperature", 1.0)),
        "labels": list(map(str, model.classes_)),
        "metrics": metrics,
        "params": params,
        "train_rows": len(train),
        "latency_context": hw,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        **(extra or {}),
    }
    meta_path = model_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=float))
    source_df = ref_df if ref_df is not None else train
    source_conf = ref_confidences if ref_confidences is not None else p_val.max(1)
    ref = build_reference(source_df["text"].tolist(), source_df["label"].tolist(),
                          source_conf, unigram_vocab(model))
    ref_path = model_dir / "reference_stats.json"
    save_reference(ref, ref_path)
    if mlflow.active_run() is not None:
        mlflow.log_artifact(str(meta_path), artifact_path="model_meta")
        mlflow.log_artifact(str(ref_path), artifact_path="model_meta")
    if not write_report:
        return meta
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / f"metrics_{name}.json").write_text(
        json.dumps({k: round(float(v), 6) for k, v in metrics.items()}, indent=2))
    return meta


def print_summary(name: str, m: dict) -> None:
    print(f"[{name}] val_macro_f1={m['val_macro_f1']:.4f} test_acc={m['test_accuracy']:.4f} "
          f"test_macro_f1={m['test_macro_f1']:.4f} ece={m['test_ece']:.4f} "
          f"ood_auroc={m['ood_auroc']:.3f} p95={m['latency_p95_ms']:.1f}ms "
          f"train={m.get('train_time_s', 0):.0f}s")
