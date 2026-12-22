"""Metric đánh giá model: accuracy, macro-F1, F1 từng lớp, calibration (ECE & Temperature Scaling),
selective accuracy, và độ trễ có ngữ cảnh phần cứng / batch size."""
from __future__ import annotations

import os
import platform
import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Áp Temperature Scaling (Guo et al., ICML 2017): softmax(z / T)."""
    t = max(float(temperature), 1e-3)
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float64)


def fit_temperature(logits: np.ndarray, y_true, classes,
                    bounds: tuple[float, float] = (0.25, 5.0), tol: float = 1e-4) -> float:
    """Tìm nhiệt độ T > 0 tối ưu hoá Negative Log-Likelihood (Cross-Entropy) trên tập validation.

    Dùng thuật toán tìm kiếm lát cắt vàng (Golden-Section Search) không cần thêm thư viện ngoài.
    Vì T > 0 chỉ co giãn đơn điệu logits, argmax (accuracy / macro-F1) được giữ nguyên 100%,
    trong khi khử hiện tượng overconfidence của mạng neural (giảm ECE và cải thiện OOD).
    """
    logits = np.asarray(logits, dtype=np.float64)
    class_to_idx = {str(c): i for i, c in enumerate(classes)}
    targets = np.array([class_to_idx[str(y)] for y in y_true], dtype=int)
    idx = np.arange(len(targets))

    def nll(temp: float) -> float:
        p = softmax_with_temperature(logits, temp)
        return float(-np.log(np.clip(p[idx, targets], 1e-12, 1.0)).mean())

    lo, hi = float(bounds[0]), float(bounds[1])
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(40):
        if abs(hi - lo) <= tol:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll(d)
    best_t = 0.5 * (lo + hi)
    return round(float(best_t if nll(best_t) <= nll(1.0) else 1.0), 4)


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


def classification_metrics(y_true, proba, classes, ood_threshold: float | None = None,
                           score: np.ndarray | None = None) -> dict:
    """`score`: điểm trong miền so với `ood_threshold` (mặc định là xác suất cực đại)."""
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
        keep = (proba.max(1) if score is None else np.asarray(score)) >= ood_threshold
        m["coverage"] = float(keep.mean())
        m["selective_accuracy"] = float((pred[keep] == y_true[keep]).mean()) if keep.any() else 0.0
    return m


def report(y_true, proba, classes) -> tuple[str, list[list[int]]]:
    classes = np.asarray(classes)
    pred = classes[proba.argmax(1)]
    rep = classification_report(y_true, pred, labels=classes, digits=4)
    cm = confusion_matrix(y_true, pred, labels=classes).tolist()
    return rep, cm


def latency_context(model, batch_size: int = 64) -> dict:
    """Ngữ cảnh phần cứng & batch size đi kèm phép đo độ trễ để đối chiếu khi chọn Champion."""
    device = str(getattr(model, "device", "cpu"))
    return {
        "device": device,
        "single_doc_batch_size": 1,
        "throughput_batch_size": int(batch_size),
        "cpu_count": os.cpu_count() or 1,
        "platform": platform.platform(),
    }


def latency_ms(model, texts: list[str], repeats: int = 50, warmup: int = 3,
               batch_size: int = 64) -> dict:
    """Độ trễ single-request (batch_size=1, có warm-up khử nhiễu cold-start) và throughput theo lô."""
    if not texts:
        return {"latency_p50_ms": 0.0, "latency_p95_ms": 0.0,
                "batch_latency_ms_per_doc": 0.0, "throughput_docs_per_s": 0.0}
    for i in range(max(warmup, 0)):
        model.predict_proba([texts[i % len(texts)]])
    times = []
    for i in range(repeats):
        t0 = time.perf_counter()
        model.predict_proba([texts[i % len(texts)]])
        times.append((time.perf_counter() - t0) * 1000)
    batch = list(texts[:min(len(texts), max(batch_size, 1))])
    t0 = time.perf_counter()
    model.predict_proba(batch)
    dt = max(time.perf_counter() - t0, 1e-9)
    return {
        "latency_p50_ms": float(np.percentile(times, 50)),
        "latency_p95_ms": float(np.percentile(times, 95)),
        "batch_latency_ms_per_doc": float((dt * 1000) / len(batch)),
        "throughput_docs_per_s": float(len(batch) / dt),
    }


def _slug(label: str) -> str:
    return label.lower().replace("/", "_").replace(" ", "_")
