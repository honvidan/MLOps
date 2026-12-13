"""Metric đánh giá model: accuracy, macro-F1, F1 từng lớp, calibration (ECE), selective accuracy, độ trễ."""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss


def expected_calibration_error(y_true, proba, classes, n_bins: int = 15) -> float:
    conf = proba.max(1)
    pred = np.asarray(classes)[proba.argmax(1)]
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y_true, proba, classes, ood_threshold: float | None = None) -> dict:
    classes = np.asarray(classes)
    y_true = np.asarray(y_true)
    pred = classes[proba.argmax(1)]
    m = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
        # log_loss giả định cột xác suất theo thứ tự nhãn đã sắp xếp
        "log_loss": float(log_loss(y_true, np.clip(proba[:, np.argsort(classes)], 1e-12, 1),
                                   labels=np.sort(classes))),
        "ece": expected_calibration_error(y_true, proba, classes),
    }
    per_class = f1_score(y_true, pred, average=None, labels=classes)
    for c, v in zip(classes, per_class):
        m[f"f1_{_slug(c)}"] = float(v)
    if ood_threshold is not None:
        keep = proba.max(1) >= ood_threshold
        m["coverage"] = float(keep.mean())
        m["selective_accuracy"] = float((pred[keep] == y_true[keep]).mean()) if keep.any() else 0.0
    return m


def report(y_true, proba, classes) -> tuple[str, list[list[int]]]:
    classes = np.asarray(classes)
    pred = classes[proba.argmax(1)]
    rep = classification_report(y_true, pred, labels=classes, digits=4)
    cm = confusion_matrix(y_true, pred, labels=classes).tolist()
    return rep, cm


def latency_ms(model, texts: list[str], repeats: int = 50) -> dict:
    """Độ trễ dự đoán 1 văn bản (p50/p95) và throughput batch."""
    times = []
    for i in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba([texts[i % len(texts)]])
        times.append((time.perf_counter() - t0) * 1000)
    batch = list(texts[:256])
    t0 = time.perf_counter()
    model.predict_proba(batch)
    dt = time.perf_counter() - t0
    return {"latency_p50_ms": float(np.percentile(times, 50)),
            "latency_p95_ms": float(np.percentile(times, 95)),
            "throughput_docs_per_s": float(len(batch) / max(dt, 1e-9))}


def _slug(label: str) -> str:
    return label.lower().replace("/", "_").replace(" ", "_")
