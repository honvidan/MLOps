"""Giải thích dự đoán ở mức từ.

- `lime`: thuật toán LIME cho văn bản (Ribeiro et al., 2016), cài đặt gọn trong repo để
  không phụ thuộc package `lime`: xoá ngẫu nhiên các từ, hỏi lại model, fit hồi quy tuyến tính
  có trọng số theo độ gần -> trọng số của từng từ. Chạy được với mọi model có `predict_proba`
  (kể cả DistilBERT).
- `linear`: với pipeline TF-IDF + model tuyến tính, đóng góp chính xác của từ = tfidf * hệ số.
"""
from __future__ import annotations

import html
import re

import numpy as np
from sklearn.feature_extraction.text import strip_accents_unicode
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from docclass.text import clean_text

_WORD = re.compile(r"\w[\w']*", re.UNICODE)


def _vocab_words(text: str) -> list[str]:
    seen, out = set(), []
    for m in _WORD.finditer(text):
        w = m.group().lower()
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _remove_words(text: str, removed: set[str]) -> str:
    return _WORD.sub(lambda m: "" if m.group().lower() in removed else m.group(), text)


def lime_explain(predict_proba, text: str, class_idx: int, num_samples: int = 500,
                 kernel_width: float = 25.0, seed: int = 0) -> dict[str, float]:
    """Trọng số LIME của từng từ (dương = đẩy về lớp `class_idx`)."""
    words = _vocab_words(text)
    if not words:
        return {}
    rng = np.random.default_rng(seed)
    d = len(words)
    masks = np.ones((num_samples, d), dtype=int)
    n_remove = rng.integers(1, d + 1, size=num_samples - 1) if d > 0 else []
    for i, k in enumerate(n_remove, start=1):
        masks[i, rng.choice(d, size=k, replace=False)] = 0
    texts = [text if i == 0 else _remove_words(text, {w for w, keep in zip(words, masks[i]) if not keep})
             for i in range(num_samples)]
    probs = np.asarray(predict_proba(texts))[:, class_idx]
    # khoảng cách cosine tới văn bản gốc (vector toàn 1), nhân 100 như bản gốc của LIME
    cos = masks.sum(1) / (np.sqrt(np.maximum(masks.sum(1), 1)) * np.sqrt(d))
    dist = (1 - cos) * 100
    weights = np.sqrt(np.exp(-(dist ** 2) / kernel_width ** 2))
    reg = Ridge(alpha=1.0, fit_intercept=True, random_state=seed)
    reg.fit(masks, probs, sample_weight=weights)
    return {w: float(c) for w, c in zip(words, reg.coef_)}


def linear_explain(pipeline: Pipeline, text: str, class_idx: int) -> dict[str, float] | None:
    """Đóng góp tfidf_j * coef_j, gộp n-gram về từng từ. None nếu model không tuyến tính."""
    clf = pipeline.named_steps.get("clf")
    vec = pipeline.named_steps.get("tfidf")
    if not isinstance(clf, LogisticRegression) or vec is None:
        return None
    x = vec.transform([text]).tocoo()
    names = vec.get_feature_names_out()
    if clf.coef_.shape[0] > 1:
        coef = clf.coef_[class_idx]
    else:  # nhị phân: coef_ ứng với classes_[1]
        coef = clf.coef_[0] if class_idx == 1 else -clf.coef_[0]
    contrib: dict[str, float] = {}
    for j, v in zip(x.col, x.data):
        toks = names[j].split()
        for t in toks:  # bigram chia đều cho 2 từ
            contrib[t] = contrib.get(t, 0.0) + float(v * coef[j]) / len(toks)
    return contrib


class TextExplainer:
    def __init__(self, model, classes):
        self.model = model
        self.classes = list(classes)

    def explain(self, text: str, label: str | None = None, method: str = "auto", top_k: int = 10,
                num_samples: int = 500) -> dict:
        proba = self.model.predict_proba([text])[0]
        idx = self.classes.index(label) if label else int(np.argmax(proba))
        weights = None
        used = method
        if method in ("auto", "linear") and isinstance(self.model, Pipeline):
            weights = linear_explain(self.model, text, idx)
            used = "linear"
        if weights is None:
            if method == "linear":
                raise ValueError("Model hiện tại không phải tuyến tính, dùng method=lime")
            weights = lime_explain(self.model.predict_proba, text, idx, num_samples=num_samples)
            used = "lime"
        ranked = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        return {
            "label": self.classes[idx],
            "probability": float(proba[idx]),
            "method": used,
            "top_words": [{"word": w, "weight": round(v, 5)} for w, v in ranked],
            "html": highlight_html(text, weights),
        }


def highlight_html(text: str, weights: dict[str, float]) -> str:
    """Tô màu từng từ: xanh = ủng hộ nhãn, đỏ = chống lại. Độ đậm theo |trọng số|."""
    norm_weights = {strip_accents_unicode(clean_text(k)): v for k, v in weights.items()}
    vmax = max((abs(v) for v in norm_weights.values()), default=0) or 1.0

    def repl(m: re.Match) -> str:
        w = m.group()
        v = norm_weights.get(strip_accents_unicode(w.lower()), 0.0)  # TF-IDF đã bỏ dấu
        if abs(v) < 0.05 * vmax:
            return html.escape(w)
        alpha = round(min(abs(v) / vmax, 1.0) * 0.8 + 0.1, 2)
        rgb = "34,139,34" if v > 0 else "220,20,60"
        return (f'<mark style="background:rgba({rgb},{alpha})" title="{v:+.4f}">'
                f"{html.escape(w)}</mark>")

    parts, last = [], 0
    for m in _WORD.finditer(text):
        parts.append(html.escape(text[last:m.start()]))
        parts.append(repl(m))
        last = m.end()
    parts.append(html.escape(text[last:]))
    return "".join(parts)
