"""Prometheus metrics + theo dõi drift văn bản trên cửa sổ request gần nhất."""
from __future__ import annotations

import threading
from collections import deque

from prometheus_client import Counter, Gauge, Histogram

from docclass.drift import compute_drift
from docclass.params import load_params
from docclass.text import mask_pii

REQUESTS = Counter("docclass_api_requests_total", "Số request", ["endpoint", "status"])
LATENCY = Histogram("docclass_api_request_latency_seconds", "Độ trễ request", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0))
PREDICTIONS = Counter("docclass_predictions_total", "Số dự đoán theo nhãn cuối (gồm unknown)", ["label"])
OOD = Counter("docclass_ood_total", "Số văn bản bị coi là ngoài miền", ["reason"])
CONFIDENCE = Histogram("docclass_prediction_confidence", "Phân phối xác suất cao nhất",
                       buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
DOC_LENGTH = Histogram("docclass_document_length_tokens", "Độ dài văn bản (token)",
                       buckets=(5, 10, 20, 30, 40, 60, 80, 120, 200, 500))
FEEDBACK = Counter("docclass_feedback_total", "Số feedback", ["kind"])  # kind = corrected | confirmed
DRIFT = Gauge("docclass_text_drift", "Chỉ số drift văn bản so với dữ liệu train", ["metric"])
WINDOW_SIZE = Gauge("docclass_drift_window_size", "Số văn bản trong cửa sổ drift")
INFERENCE = Histogram("docclass_model_inference_seconds", "Thời gian model dự đoán (không gồm HTTP)",
                      ["model_name", "batch"],
                      buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5))
DRIFT_DETECTED = Gauge("docclass_drift_detected", "1 nếu có chỉ số drift vượt ngưỡng trong params.yaml")
RELOADS = Counter("docclass_model_reloads_total", "Số lần nạp lại model (sau retrain)")
MODEL_INFO = Gauge("docclass_model_info", "Model đang phục vụ", ["model_name", "version"])
OOD_THRESHOLD = Gauge("docclass_ood_threshold", "Ngưỡng confidence cho OOD")


class DriftMonitor:
    """Giữ N văn bản gần nhất, tính lại drift mỗi `every` văn bản mới."""

    def __init__(self, reference: dict | None, window: int = 500, every: int = 50, min_rows: int = 100,
                 thresholds: dict | None = None):
        self.reference = reference
        self.thresholds = thresholds if thresholds is not None else \
            load_params("retrain").get("drift_thresholds", {})
        self.buffer: deque[tuple[str, str, float, float]] = deque(maxlen=window)
        self.every, self.min_rows = every, min_rows
        self._since = 0
        self._lock = threading.Lock()
        self.latest: dict[str, float] = {}

    def add(self, texts: list[str], labels: list[str], confidences: list[float], oov: list[float]) -> None:
        if self.reference is None:
            return
        masked_texts = [mask_pii(str(t)) for t in texts]
        with self._lock:
            self.buffer.extend(zip(masked_texts, labels, confidences, oov))
            self._since += len(texts)
            WINDOW_SIZE.set(len(self.buffer))
            if self._since >= self.every and len(self.buffer) >= self.min_rows:
                self._since = 0
                t, lab, c, o = zip(*self.buffer)
                self.latest = compute_drift(self.reference, list(t), list(lab), list(c), list(o))
                for k, v in self.latest.items():
                    DRIFT.labels(metric=k).set(v)
                DRIFT_DETECTED.set(1 if self.drifted() else 0)

    def drifted(self) -> dict[str, float]:
        """Các chỉ số đang vượt ngưỡng."""
        return {k: v for k, v in self.latest.items() if k in self.thresholds and v > self.thresholds[k]}
