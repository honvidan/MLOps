"""Lớp phục vụ dự đoán dùng chung cho API, script và test: model + phát hiện OOD + routing."""
from __future__ import annotations

import logging
import os
import time
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np

from docclass import config
from docclass.drift import load_reference
from docclass.explain import TextExplainer
from docclass.model_io import champion_name, load_model, load_registry_artifacts, read_metadata
from docclass.models import unigram_vocab
from docclass.ood import OODDetector, predict_with_score

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def news_vocab() -> frozenset[str]:
    """Từ điển của tập train (sinh bởi `scripts/build_news_vocab.py`) cho model không có vectorizer.

    Transformer cắt mọi chuỗi thành subword nên không tự biết từ lạ; thiếu từ điển thì chuỗi gõ bừa có thể lọt qua."""
    return frozenset(resources.files("docclass.resources").joinpath("news_vocab.txt")
                     .read_text(encoding="utf-8").split())


class Predictor:
    def __init__(self, model, metadata: dict | None = None, reference_stats: dict | None = None):
        self.model = model
        self.metadata = metadata or {}
        self.reference_stats = reference_stats
        self.name = str(self.metadata.get("model_name", "unknown"))
        self.classes = [str(c) for c in model.classes_]
        self.ood = OODDetector(
            threshold=float(os.getenv("OOD_THRESHOLD", self.metadata.get("ood_threshold",
                                                                         config.DEFAULT_OOD_THRESHOLD))),
            max_oov_ratio=config.MAX_OOV_RATIO, vocabulary=unigram_vocab(model) or news_vocab())
        self.has_ood_scorer = getattr(model, "ood_scorer", None) is not None
        self.explainer = TextExplainer(model, self.classes)
        self.last_inference_s = 0.0

    @classmethod
    def load(cls, models_dir: Path | None = None, name: str | None = None) -> Predictor:
        """Thứ tự ưu tiên: `name` / MODEL_NAME > MLFLOW_MODEL_URI (Single Source of Truth) > champion.json."""
        forced_name = name or os.getenv("MODEL_NAME")
        uri = None if forced_name else os.getenv("MLFLOW_MODEL_URI")
        ref_stats = None
        if uri:
            try:
                model, reg_meta, ref_stats = load_registry_artifacts(uri)
                local_meta = read_metadata(reg_meta["model_name"], models_dir)
                meta = {**local_meta, **reg_meta}
            except Exception as exc:
                log.warning("Không nạp được từ MLFLOW_MODEL_URI=%s (%s); chuyển sang đĩa cục bộ.", uri, exc)
                model, meta = load_model(champion_name(models_dir), models_dir)
        else:
            model, meta = load_model(forced_name or champion_name(models_dir), models_dir)
        if ref_stats is None:
            root = Path(models_dir or config.MODELS_DIR)
            cand_ref = root / str(meta.get("model_name", "")) / "reference_stats.json"
            ref_stats = load_reference(cand_ref if cand_ref.exists() else root / "reference_stats.json")
        log.info("Loaded model %s v%s", meta.get("model_name"), meta.get("version"))
        return cls(model, meta, reference_stats=ref_stats)

    def predict(self, texts: list[str], top_k: int = len(config.LABELS)) -> list[dict]:
        t0 = time.perf_counter()
        proba, score = predict_with_score(self.model, list(texts))
        self.last_inference_s = time.perf_counter() - t0
        decisions = self.ood.decide(list(texts), proba, score if self.has_ood_scorer else None)
        out = []
        for p, (is_ood, reason, oov) in zip(proba, decisions):
            order = np.argsort(p)[::-1]
            best = self.classes[order[0]]
            label = config.UNKNOWN_LABEL if is_ood else best
            out.append({
                "label": label,
                "predicted_class": best,
                "confidence": float(p[order[0]]),
                "route_to": config.ROUTING.get(label, config.ROUTING[config.UNKNOWN_LABEL]),
                "is_out_of_domain": bool(is_ood),
                "ood_reason": reason,
                "oov_ratio": round(oov, 4),
                "top_k": [{"label": self.classes[i], "probability": round(float(p[i]), 4)}
                          for i in order[:top_k]],
            })
        return out

    def explain(self, text: str, **kw) -> dict:
        return self.explainer.explain(text, **kw)
