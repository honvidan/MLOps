"""Phát hiện văn bản ngoài miền (out-of-domain).

Hai tín hiệu:
1. Xác suất cao nhất của model (max softmax probability) thấp hơn ngưỡng.
2. Tỉ lệ từ không có trong từ điển TF-IDF quá cao (chỉ áp dụng cho model TF-IDF).
Văn bản bị đánh dấu OOD trả nhãn "unknown" và được chuyển cho người xử lý.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import numpy as np
from sklearn.metrics import roc_auc_score

from docclass import config
from docclass.text import clean_text, tokenize


def load_ood_samples() -> list[str]:
    raw = resources.files("docclass.resources").joinpath("ood_samples.txt").read_text(encoding="utf-8")
    return [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]


def oov_ratio(texts: list[str], vocabulary: set[str] | None) -> np.ndarray:
    """Tỉ lệ token (unigram) không có trong từ điển."""
    if not vocabulary:
        return np.zeros(len(texts))
    out = []
    for t in texts:
        toks = tokenize(clean_text(t))
        out.append(1.0 if not toks else sum(tok not in vocabulary for tok in toks) / len(toks))
    return np.array(out)


def choose_threshold(max_proba_in_domain: np.ndarray, coverage: float = config.OOD_TARGET_COVERAGE) -> float:
    """Ngưỡng sao cho `coverage` văn bản trong miền vẫn được chấp nhận."""
    return float(np.quantile(max_proba_in_domain, 1 - coverage))


@dataclass
class OODDetector:
    threshold: float = config.DEFAULT_OOD_THRESHOLD
    max_oov_ratio: float = config.MAX_OOV_RATIO
    vocabulary: set[str] | None = None

    def decide(self, texts: list[str], proba: np.ndarray) -> list[tuple[bool, str | None, float]]:
        """Trả về [(is_ood, reason, oov_ratio)] cho từng văn bản."""
        oov = oov_ratio(texts, self.vocabulary)
        conf = proba.max(axis=1)
        out = []
        for t, c, o in zip(texts, conf, oov):
            if len(clean_text(t)) < config.MIN_TEXT_CHARS:
                out.append((True, "empty_text", float(o)))
            elif self.vocabulary and o > self.max_oov_ratio:
                out.append((True, "high_oov_ratio", float(o)))
            elif c < self.threshold:
                out.append((True, "low_confidence", float(o)))
            else:
                out.append((False, None, float(o)))
        return out


def evaluate_ood(model, in_texts: list[str], ood_texts: list[str], detector: OODDetector) -> dict:
    """AUROC của max-proba và tỉ lệ phát hiện / báo nhầm tại ngưỡng đã chọn."""
    p_in = model.predict_proba(list(in_texts))
    p_out = model.predict_proba(list(ood_texts))
    scores = np.concatenate([p_in.max(1), p_out.max(1)])
    y = np.concatenate([np.zeros(len(p_in)), np.ones(len(p_out))])
    flag_in = np.array([d[0] for d in detector.decide(list(in_texts), p_in)])
    flag_out = np.array([d[0] for d in detector.decide(list(ood_texts), p_out)])
    return {
        "ood_auroc": float(roc_auc_score(y, -scores)),
        "ood_detection_rate": float(flag_out.mean()),
        "in_domain_rejection_rate": float(flag_in.mean()),
    }
