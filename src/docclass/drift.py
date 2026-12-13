"""Phát hiện drift cho dữ liệu văn bản.

So sánh cửa sổ request gần nhất với thống kê tham chiếu lúc train:
- length_psi: PSI phân phối độ dài văn bản (số token)
- vocab_js: Jensen-Shannon divergence phân phối từ (top-N từ phổ biến + "khác")
- oov_rate: tỉ lệ token ngoài từ điển trung bình
- label_psi: PSI phân phối nhãn dự đoán so với phân phối nhãn lúc train (prior shift)
- confidence_psi: PSI phân phối độ tự tin của model
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from docclass import config
from docclass.text import clean_text, tokenize

EPS = 1e-4
CONF_BINS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(np.asarray(p, float), 1e-12, None)
    q = np.clip(np.asarray(q, float), 1e-12, None)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def _hist(values, edges) -> list[float]:
    counts, _ = np.histogram(values, bins=edges)
    return (counts / max(counts.sum(), 1)).tolist()


def build_reference(texts: list[str], labels: list[str], confidences: np.ndarray,
                    vocabulary: set[str] | None, top_n: int = 2000) -> dict:
    toks = [tokenize(clean_text(t)) for t in texts]
    lengths = np.array([len(t) for t in toks])
    edges = np.unique(np.quantile(lengths, np.linspace(0, 1, 11)))
    edges[0], edges[-1] = 0, max(edges[-1], 1) * 10
    counter = Counter(w for t in toks for w in t)
    total = sum(counter.values())
    top = [w for w, _ in counter.most_common(top_n)]
    vocab_dist = [counter[w] / total for w in top]
    vocab_dist.append(1 - sum(vocab_dist))
    oov = [sum(w not in vocabulary for w in t) / max(len(t), 1) for t in toks] if vocabulary else [0.0]
    label_counts = Counter(labels)
    return {
        "length_edges": edges.tolist(),
        "length_dist": _hist(lengths, edges),
        "top_words": top,
        "vocab_dist": vocab_dist,
        "oov_mean": float(np.mean(oov)),
        "labels": config.LABELS,
        "label_dist": [label_counts.get(c, 0) / max(len(labels), 1) for c in config.LABELS],
        "confidence_dist": _hist(confidences, CONF_BINS),
    }


def compute_drift(reference: dict, texts: list[str], pred_labels: list[str], confidences: list[float],
                  oov_ratios: list[float]) -> dict[str, float]:
    toks = [tokenize(clean_text(t)) for t in texts]
    lengths = [len(t) for t in toks]
    idx = {w: i for i, w in enumerate(reference["top_words"])}
    counts = np.zeros(len(reference["vocab_dist"]))
    for t in toks:
        for w in t:
            counts[idx.get(w, -1)] += 1
    labels = reference["labels"]
    lab_counts = Counter(pred_labels)
    lab_dist = [lab_counts.get(c, 0) / max(len(pred_labels), 1) for c in labels]
    return {
        "length_psi": psi(reference["length_dist"], _hist(lengths, reference["length_edges"])),
        "vocab_js": js_divergence(reference["vocab_dist"], counts if counts.sum() else np.ones_like(counts)),
        "oov_rate": float(np.mean(oov_ratios)) if len(oov_ratios) else 0.0,
        "oov_rate_delta": float(np.mean(oov_ratios) - reference["oov_mean"]) if len(oov_ratios) else 0.0,
        "label_psi": psi(reference["label_dist"], lab_dist),
        "confidence_psi": psi(reference["confidence_dist"], _hist(confidences, CONF_BINS)),
    }


def save_reference(ref: dict, path: Path | None = None) -> None:
    path = Path(path or config.MODELS_DIR / "reference_stats.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ref))


def load_reference(path: Path | None = None) -> dict | None:
    path = Path(path or config.MODELS_DIR / "reference_stats.json")
    return json.loads(path.read_text()) if path.exists() else None
