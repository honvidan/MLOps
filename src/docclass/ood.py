"""Phát hiện văn bản ngoài miền (out-of-domain).

Giao thức chuẩn (Unsupervised Threshold Calibration + Independent Zero-shot Evaluation):
1. Hiệu chỉnh ngưỡng (Calibration): chỉ dùng phân phối xác suất đã hiệu chỉnh nhiệt độ trên tập
   validation In-Distribution (AG News) để đảm bảo giữ lại `coverage = 95%` (TPR = 95%), hoàn toàn
   KHÔNG nhìn thấy dữ liệu OOD lúc train/tune (tránh overfitting vào một loại OOD cụ thể).
   Model Transformer có thể thay xác suất cực đại bằng `MahalanobisScorer` (khoảng cách tới 4 nhóm chủ đề);
   ngưỡng vẫn chọn theo cùng cách trên validation.
2. Kiểm định độc lập (Evaluation): đo `ood_auroc`, `ood_fpr95`, `ood_detection_rate` trên bộ mẫu
   benchmark ngoài miền độc lập (`docclass.resources/ood_samples.txt`, gồm 8 nhóm miền ngoài tin tức)
   đối chiếu với mẫu `test` trong miền.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from docclass import config
from docclass.text import clean_text, tokenize


def load_ood_samples() -> list[str]:
    raw = resources.files("docclass.resources").joinpath("ood_samples.txt").read_text(encoding="utf-8")
    return [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]


@dataclass
class MahalanobisScorer:
    """Điểm trong miền từ vector [CLS]: khoảng cách Mahalanobis bình phương tới tâm chủ đề gần nhất.

    Điểm = 0,5 ^ (khoảng cách / `scale`), nằm trong (0, 1], càng gần các chủ đề đã học thì càng cao.
    `scale` đặt trên validation sao cho `coverage` bài trong miền có điểm >= 0,5.
    """
    means: np.ndarray       # (số lớp, số chiều)
    precision: np.ndarray   # (số chiều, số chiều), hiệp phương sai chung giữa các lớp, co Ledoit-Wolf
    scale: float = 1.0

    @classmethod
    def fit(cls, vectors: np.ndarray, labels, val_vectors: np.ndarray,
            coverage: float = config.OOD_TARGET_COVERAGE) -> MahalanobisScorer:
        from sklearn.covariance import LedoitWolf

        x, y = np.asarray(vectors, dtype=np.float64), np.asarray(labels)
        classes, idx = np.unique(y, return_inverse=True)
        means = np.stack([x[y == c].mean(0) for c in classes])
        precision = LedoitWolf(assume_centered=True).fit(x - means[idx]).precision_
        scorer = cls(means, precision)
        scorer.scale = max(float(np.quantile(scorer.distance(val_vectors), coverage)), 1e-12)
        return scorer

    def distance(self, vectors: np.ndarray) -> np.ndarray:
        x = np.asarray(vectors, dtype=np.float64)
        out = np.empty((len(x), len(self.means)))
        for k, mu in enumerate(self.means):
            d = x - mu
            out[:, k] = np.einsum("nd,nd->n", d @ self.precision, d)
        return out.min(axis=1)

    def score(self, vectors: np.ndarray) -> np.ndarray:
        return np.exp2(-self.distance(vectors) / self.scale)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, means=self.means, precision=self.precision, scale=self.scale)

    @classmethod
    def load(cls, path: Path) -> MahalanobisScorer:
        with np.load(path) as z:
            return cls(z["means"], z["precision"], float(z["scale"]))


def predict_with_score(model, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(xác suất, điểm trong miền) từ một lần chạy model. Không có scorer riêng thì điểm = xác suất cực đại."""
    if getattr(model, "ood_scorer", None) is not None:
        return model.predict_proba_and_score(texts)
    proba = np.asarray(model.predict_proba(texts))
    return proba, proba.max(axis=1) if len(proba) else np.zeros(0)


def oov_ratio(texts: list[str], vocabulary: set[str] | None) -> np.ndarray:
    """Tỉ lệ token (unigram) không có trong từ điển."""
    if not vocabulary:
        return np.zeros(len(texts))
    out = []
    for t in texts:
        toks = tokenize(clean_text(t))
        out.append(1.0 if not toks else sum(tok not in vocabulary for tok in toks) / len(toks))
    return np.array(out)


def choose_threshold(score_in_domain: np.ndarray, coverage: float = config.OOD_TARGET_COVERAGE) -> float:
    """Ngưỡng không giám sát trên ID validation sao cho giữ được `coverage` (TPR) văn bản trong miền."""
    return float(np.quantile(score_in_domain, 1 - coverage))


def in_domain_score(texts: list[str], proba: np.ndarray, vocabulary: set[str] | None = None,
                    max_oov_ratio: float = config.MAX_OOV_RATIO, score: np.ndarray | None = None) -> np.ndarray:
    """Điểm tin cậy trong miền tổng hợp: kết hợp `score` (mặc định là xác suất cực đại đã hiệu chỉnh nhiệt độ),
    kiểm tra văn bản rỗng và phạt nặng khi tỉ lệ OOV vượt ngưỡng."""
    conf = np.array(np.asarray(proba).max(axis=1) if score is None else score, dtype=float)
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

    def decide(self, texts: list[str], proba: np.ndarray,
               score: np.ndarray | None = None) -> list[tuple[bool, str | None, float]]:
        """Trả về [(is_ood, reason, oov_ratio)] cho từng văn bản. `score` là điểm của scorer riêng (nếu có)."""
        oov = oov_ratio(texts, self.vocabulary)
        conf = proba.max(axis=1) if score is None else score
        low = "low_confidence" if score is None else "far_from_topics"
        out = []
        for t, c, o in zip(texts, conf, oov):
            if len(clean_text(t)) < config.MIN_TEXT_CHARS:
                out.append((True, "empty_text", float(o)))
            elif self.vocabulary and o > self.max_oov_ratio:
                out.append((True, "high_oov_ratio", float(o)))
            elif c < self.threshold:
                out.append((True, low, float(o)))
            else:
                out.append((False, None, float(o)))
        return out


def evaluate_ood(model, in_texts: list[str], ood_texts: list[str], detector: OODDetector) -> dict:
    """Đánh giá zero-shot trên tập ID test vs tập OOD độc lập: AUROC, FPR@95TPR và tỉ lệ bắt OOD."""
    in_list, ood_list = list(in_texts), list(ood_texts)
    p_in, raw_in = predict_with_score(model, in_list)
    p_out, raw_out = predict_with_score(model, ood_list)
    s_in = in_domain_score(in_list, p_in, detector.vocabulary, detector.max_oov_ratio, raw_in)
    s_out = in_domain_score(ood_list, p_out, detector.vocabulary, detector.max_oov_ratio, raw_out)
    scores = np.concatenate([s_in, s_out])
    y = np.concatenate([np.zeros(len(s_in)), np.ones(len(s_out))])
    thr_95 = choose_threshold(s_in, coverage=0.95)
    fpr95 = float((s_out >= thr_95).mean())
    flag_in = np.array([d[0] for d in detector.decide(in_list, p_in, raw_in)])
    flag_out = np.array([d[0] for d in detector.decide(ood_list, p_out, raw_out)])
    return {
        "ood_auroc": float(roc_auc_score(y, -scores)),
        "ood_fpr95": fpr95,
        "ood_detection_rate": float(flag_out.mean()),
        "in_domain_rejection_rate": float(flag_in.mean()),
    }
