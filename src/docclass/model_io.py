"""Nạp/lưu model theo tên (baseline | distilbert | roberta), đọc champion.json và đồng bộ từ MLflow Registry."""
from __future__ import annotations

import json
import logging
import os
import tempfile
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
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"model_name": name}
    champ = read_champion(models_dir) or {}
    if champ.get("versions", {}).get(name) and champ.get("model_uris", {}).get(name) == meta.get("model_uri"):
        meta["version"] = champ["versions"][name]
    return meta


def read_champion(models_dir: Path | None = None) -> dict | None:
    p = Path(models_dir or config.MODELS_DIR) / CHAMPION_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_champion(info: dict, models_dir: Path | None = None) -> None:
    d = Path(models_dir or config.MODELS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    (d / CHAMPION_FILE).write_text(json.dumps(info, indent=2, default=float, ensure_ascii=False), encoding="utf-8")


def champion_name(models_dir: Path | None = None) -> str:
    """MODEL_NAME (env) > champion.json > model đã train (ưu tiên roberta, rồi distilbert)."""
    forced = os.getenv("MODEL_NAME")
    if forced:
        return forced
    info = read_champion(models_dir)
    if info and is_trained(info["champion"], models_dir):
        return info["champion"]
    for name in ("roberta", "distilbert", "baseline"):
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


def load_registry_artifacts(uri: str) -> tuple[object, dict, dict | None]:
    """Nạp trọn bộ (model, metadata, reference_stats) trực tiếp từ MLflow Model Registry làm Single Source of Truth."""
    import mlflow

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    model = load_from_registry(uri)
    inferred_name = "distilbert" if hasattr(model, "tokenizer") else "baseline"
    meta: dict = {"model_name": inferred_name, "source": uri}
    ref_stats: dict | None = None
    try:
        client = mlflow.MlflowClient()
        run_id = None
        if uri.startswith("models:/"):
            spec = uri[len("models:/"):]
            if "@" in spec:
                reg_name, alias = spec.split("@", 1)
                mv = client.get_model_version_by_alias(reg_name, alias)
            else:
                reg_name, ver = spec.split("/", 1)
                mv = client.get_model_version(reg_name, ver)
            meta["version"] = str(mv.version)
            run_id = mv.run_id
            if mv.tags and mv.tags.get("model_name"):          # phân biệt distilbert và roberta
                meta["model_name"] = mv.tags["model_name"]
            if mv.tags and "ood_threshold" in mv.tags:
                meta["ood_threshold"] = float(mv.tags["ood_threshold"])
        elif uri.startswith("runs:/"):
            run_id = uri[len("runs:/"):].split("/", 1)[0]
        if run_id:
            with tempfile.TemporaryDirectory() as tmp:
                local_dir = Path(client.download_artifacts(run_id, "model_meta", tmp))
                if (local_dir / "metadata.json").exists():
                    run_meta = json.loads((local_dir / "metadata.json").read_text())
                    meta = {**run_meta, **meta}
                if (local_dir / "reference_stats.json").exists():
                    ref_stats = json.loads((local_dir / "reference_stats.json").read_text())
    except Exception as exc:
        log.debug("Registry metadata fallback to local files: %s", exc)
    return model, meta, ref_stats
