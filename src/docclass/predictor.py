"""Lớp phục vụ dự đoán dùng chung cho API, script và test: model + phát hiện OOD + routing."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np

from docclass import config
from docclass.explain import TextExplainer
from docclass.model_io import champion_name, load_from_registry, load_model, read_metadata
from docclass.models import unigram_vocab
from docclass.ood import OODDetector

log = logging.getLogger(__name__)


class Predictor:
    def __init__(self, model, metadata: dict | None = None):
        self.model = model
        self.metadata = metadata or {}
        self.name = str(self.metadata.get("model_name", "unknown"))
        self.classes = [str(c) for c in model.classes_]
        self.ood = OODDetector(
            threshold=float(os.getenv("OOD_THRESHOLD", self.metadata.get("ood_threshold",
                                                                         config.DEFAULT_OOD_THRESHOLD))),
            max_oov_ratio=config.MAX_OOV_RATIO, vocabulary=unigram_vocab(model))
        self.explainer = TextExplainer(model, self.classes)
        self.last_inference_s = 0.0

    @classmethod
    def load(cls, models_dir: Path | None = None, name: str | None = None) -> Predictor:
        """MLFLOW_MODEL_URI (vd. models:/agnews-classifier@champion) > `name` / MODEL_NAME > champion.json."""
        uri = os.getenv("MLFLOW_MODEL_URI")
        if uri:
            model = load_from_registry(uri)
            meta = {"model_name": "distilbert" if hasattr(model, "tokenizer") else "baseline", "source": uri}
            meta = {**read_metadata(meta["model_name"], models_dir), **meta}
        else:
            model, meta = load_model(name or champion_name(models_dir), models_dir)
        log.info("Loaded model %s v%s", meta.get("model_name"), meta.get("version"))
        return cls(model, meta)

    def predict(self, texts: list[str], top_k: int = 3) -> list[dict]:
        t0 = time.perf_counter()
        proba = np.asarray(self.model.predict_proba(list(texts)))
        self.last_inference_s = time.perf_counter() - t0
        decisions = self.ood.decide(list(texts), proba)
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
