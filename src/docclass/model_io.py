"""Nạp/lưu model theo tên (baseline | distilbert) và đọc lựa chọn champion (models/champion.json)."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib

from docclass import config

log = logging.getLogger(__name__)
CHAMPION_FILE = "champion.json"


def model_dir(name: str, models_dir: Path | None = None) -> Path:
    return Path(models_dir or config.MODELS_DIR) / name


def is_trained(name: str, models_dir: Path | None = None) -> bool:
    d = model_dir(name, models_dir)
    return (d / "metadata.json").exists() and ((d / "model.joblib").exists() or (d / "labels.json").exists())


def read_metadata(name: str, models_dir: Path | None = None) -> dict:
    """metadata.json của model + version trong Model Registry (lấy từ champion.json, do stage select ghi)."""
    p = model_dir(name, models_dir) / "metadata.json"
    meta = json.loads(p.read_text()) if p.exists() else {"model_name": name}
    champ = read_champion(models_dir) or {}
    if champ.get("versions", {}).get(name) and champ.get("model_uris", {}).get(name) == meta.get("model_uri"):
        meta["version"] = champ["versions"][name]
    return meta


def read_champion(models_dir: Path | None = None) -> dict | None:
    p = Path(models_dir or config.MODELS_DIR) / CHAMPION_FILE
    return json.loads(p.read_text()) if p.exists() else None


def write_champion(info: dict, models_dir: Path | None = None) -> None:
    d = Path(models_dir or config.MODELS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    (d / CHAMPION_FILE).write_text(json.dumps(info, indent=2, default=float, ensure_ascii=False))


def champion_name(models_dir: Path | None = None) -> str:
    """MODEL_NAME (env) > champion.json > model đã train (ưu tiên distilbert)."""
    forced = os.getenv("MODEL_NAME")
    if forced:
        return forced
    info = read_champion(models_dir)
    if info and is_trained(info["champion"], models_dir):
        return info["champion"]
    for name in ("distilbert", "baseline"):
        if is_trained(name, models_dir):
            return name
    raise FileNotFoundError(f"Chưa có model nào trong {models_dir or config.MODELS_DIR}. Chạy `dvc repro` trước.")


def load_model(name: str, models_dir: Path | None = None):
    """Trả về (model, metadata). Model có `classes_` và `predict_proba(list[str])`."""
    d = model_dir(name, models_dir)
    meta = read_metadata(name, models_dir)
    if (d / "labels.json").exists():
        from docclass.transformer import TransformerClassifier
        model = TransformerClassifier.load(d, device=os.getenv("INFERENCE_DEVICE") or None)
    else:
        model = joblib.load(d / "model.joblib")
    return model, meta


def load_from_registry(uri: str):
    """Nạp model từ MLflow (vd. models:/agnews-classifier@champion), cả sklearn lẫn pyfunc DistilBERT."""
    import mlflow.pyfunc

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    pf = mlflow.pyfunc.load_model(uri)
    if "sklearn" in pf.metadata.flavors:
        import mlflow.sklearn
        return mlflow.sklearn.load_model(uri)
    return pf.unwrap_python_model().clf
