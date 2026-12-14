"""Phát hiện văn bản ngoài miền (out-of-domain).

Giao thức chuẩn (Unsupervised Threshold Calibration + Independent Zero-shot Evaluation):
1. Hiệu chỉnh ngưỡng (Calibration): chỉ dùng phân phối xác suất đã hiệu chỉnh nhiệt độ trên tập
   validation In-Distribution (AG News) để đảm bảo giữ lại `coverage = 95%` (TPR = 95%), hoàn toàn
   KHÔNG nhìn thấy dữ liệu OOD lúc train/tune (tránh overfitting vào một loại OOD cụ thể).
2. Kiểm định độc lập (Evaluation): đo `ood_auroc`, `ood_fpr95`, `ood_detection_rate` trên bộ mẫu
   benchmark ngoài miền độc lập (`docclass.resources/ood_samples.txt`, gồm 8 nhóm miền ngoài tin tức)
   đối chiếu với mẫu `test` trong miền.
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
    """Ngưỡng không giám sát trên ID validation sao cho giữ được `coverage` (TPR) văn bản trong miền."""
    return float(np.quantile(max_proba_in_domain, 1 - coverage))


def in_domain_score(texts: list[str], proba: np.ndarray, vocabulary: set[str] | None = None,
                    max_oov_ratio: float = config.MAX_OOV_RATIO) -> np.ndarray:
    """Điểm tin cậy trong miền tổng hợp: kết hợp xác suất cực đại (đã hiệu chỉnh nhiệt độ),
    kiểm tra văn bản rỗng và phạt nặng khi tỉ lệ OOV vượt ngưỡng."""
    conf = np.asarray(proba).max(axis=1).astype(float).copy()
    oov = oov_ratio(texts, vocabulary)
    for i, (t, o) in enumerate(zip(texts, oov)):
        if len(clean_text(t)) < config.MIN_TEXT_CHARS:
            conf[i] = 0.0
        elif vocabulary and o > max_oov_ratio:
            conf[i] *= max(0.0, 1.0 - o)
    return conf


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
    """Đánh giá zero-shot trên tập ID test vs tập OOD độc lập: AUROC, FPR@95TPR và tỉ lệ bắt OOD."""
    in_list, ood_list = list(in_texts), list(ood_texts)
    p_in = np.asarray(model.predict_proba(in_list))
    p_out = np.asarray(model.predict_proba(ood_list))
    s_in = in_domain_score(in_list, p_in, detector.vocabulary, detector.max_oov_ratio)
    s_out = in_domain_score(ood_list, p_out, detector.vocabulary, detector.max_oov_ratio)
    scores = np.concatenate([s_in, s_out])
    y = np.concatenate([np.zeros(len(s_in)), np.ones(len(s_out))])
    thr_95 = choose_threshold(s_in, coverage=0.95)
    fpr95 = float((s_out >= thr_95).mean())
    flag_in = np.array([d[0] for d in detector.decide(in_list, p_in)])
    flag_out = np.array([d[0] for d in detector.decide(ood_list, p_out)])
    return {
        "ood_auroc": float(roc_auc_score(y, -scores)),
        "ood_fpr95": fpr95,
        "ood_detection_rate": float(flag_out.mean()),
        "in_domain_rejection_rate": float(flag_in.mean()),
    }
