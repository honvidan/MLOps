"""Stage `select`: so sánh champion / challenger, đăng ký MLflow Model Registry, chọn model phục vụ.

Luật chọn (mục `select` của params.yaml):
1. Model đủ điều kiện nếu val macro-F1 >= min_val_macro_f1 và p95 độ trễ <= max_latency_p95_ms.
2. Trong các model đủ điều kiện, model có `metric` (mặc định val_macro_f1, chấm trên CÙNG tập val) cao nhất
   là champion, model còn lại là challenger.
3. Cả hai được đăng ký vào registered model `agnews-classifier`; alias `champion` và `challenger`
   trỏ tới version tương ứng. API đọc models/champion.json (hoặc alias champion nếu đặt MLFLOW_MODEL_URI).

    python -m docclass.champion
"""
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

import mlflow

from docclass import config
from docclass.model_io import is_trained, model_dir, read_champion, read_metadata, write_champion
from docclass.params import load_params

log = logging.getLogger(__name__)
COLS = ["val_macro_f1", "test_accuracy", "test_macro_f1", "test_ece", "ood_auroc", "test_coverage",
        "test_selective_accuracy", "latency_p50_ms", "latency_p95_ms", "throughput_docs_per_s", "train_time_s",
        "model_size_mb"]


def decide(candidates: dict[str, dict], metric: str = "val_macro_f1", max_latency_p95_ms: float = 300,
           min_val_macro_f1: float = 0.8) -> tuple[str, str | None, dict]:
    """Trả về (champion, challenger, lý do) từ {tên: metrics}."""
    reasons = {}
    eligible = []
    for name, m in candidates.items():
        why = []
        if m.get("val_macro_f1", 0) < min_val_macro_f1:
            why.append(f"val_macro_f1 {m.get('val_macro_f1', 0):.4f} < {min_val_macro_f1}")
        if m.get("latency_p95_ms", 0) > max_latency_p95_ms:
            why.append(f"p95 {m.get('latency_p95_ms', 0):.1f}ms > {max_latency_p95_ms}ms")
        reasons[name] = "; ".join(why) or "đủ điều kiện"
        if not why:
            eligible.append(name)
    pool = eligible or list(candidates)
    ranked = sorted(pool, key=lambda n: candidates[n].get(metric, 0), reverse=True)
    champion = ranked[0]
    challenger = next((n for n in candidates if n != champion), None)
    reasons["rule"] = (f"cao nhất {metric} trong các model đủ điều kiện (val_macro_f1 >= {min_val_macro_f1}, "
                       f"p95 <= {max_latency_p95_ms}ms)" + ("" if eligible else "; không model nào đủ điều kiện"))
    return champion, challenger, reasons


def register(name: str, meta: dict, alias: str, client: mlflow.MlflowClient, previous: dict) -> str | None:
    """Đăng ký model_uri của lần train (nếu chưa đăng ký) và gắn alias. Trả về số version."""
    uri = meta.get("model_uri")
    if not uri:
        return None
    reg = config.REGISTERED_MODEL_NAME
    version = previous.get("versions", {}).get(name) if previous.get("model_uris", {}).get(name) == uri else None
    if version is None:
        mv = mlflow.register_model(uri, reg, tags={"model_name": name})
        version = str(mv.version)
        for k in ("val_macro_f1", "test_accuracy", "latency_p95_ms"):
            if k in meta.get("metrics", {}):
                client.set_model_version_tag(reg, version, k, f"{meta['metrics'][k]:.4f}")
        client.set_model_version_tag(reg, version, "ood_threshold", f"{meta['ood_threshold']:.4f}")
    client.set_registered_model_alias(reg, alias, version)
    return str(version)


def run(models_dir: Path | None = None, use_registry: bool = True) -> dict:
    p = load_params("select")
    names = [n for n in config.MODEL_NAMES if is_trained(n, models_dir)]
    if not names:
        raise FileNotFoundError("Chưa có model nào được train")
    metas = {n: read_metadata(n, models_dir) for n in names}
    champion, challenger, reasons = decide({n: m["metrics"] for n, m in metas.items()},
                                           p.get("metric", "val_macro_f1"), p.get("max_latency_p95_ms", 300),
                                           p.get("min_val_macro_f1", 0.8))
    versions = {}
    previous = read_champion(models_dir) or {}
    if use_registry:
        try:
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            client = mlflow.MlflowClient()
            for name, alias in ((champion, "champion"), (challenger, "challenger")):
                if name:
                    versions[name] = register(name, metas[name], alias, client, previous)
        except Exception as exc:  # registry không bắt buộc khi chạy offline
            log.warning("Model registry skipped: %s", exc)

    # Không ghi vào models/<tên>/ (output của stage train trong DVC); version trong registry nằm ở champion.json
    info = {"champion": champion, "challenger": challenger, "registered_model": config.REGISTERED_MODEL_NAME,
            "versions": {n: v for n, v in versions.items() if v},
            "model_uris": {n: metas[n].get("model_uri") for n in names if versions.get(n)},
            "reasons": reasons, "decided_at": datetime.now(timezone.utc).isoformat(),
            "metrics": {n: {c: metas[n]["metrics"].get(c) for c in COLS} for n in names}}
    write_champion(info, models_dir)
    root = Path(models_dir or config.MODELS_DIR)
    shutil.copy(model_dir(champion, models_dir) / "reference_stats.json", root / "reference_stats.json")
    write_comparison(info)
    print(f"==> champion: {champion} (v{versions.get(champion, 'local')}), challenger: {challenger}")
    return info


def write_comparison(info: dict) -> None:
    lines = ["# So sánh model (champion / challenger)", "",
             f"Luật: {info['reasons']['rule']}.", "",
             "| Model | Vai trò | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 2) + "|"]
    for n, m in info["metrics"].items():
        role = "**champion**" if n == info["champion"] else "challenger"

        def fmt(v):
            return "-" if v is None else (f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}")
        lines.append(f"| {n} | {role} | " + " | ".join(fmt(m.get(c)) for c in COLS) + " |")
    lines += ["", "Điều kiện từng model: " + "; ".join(f"{k}: {v}" for k, v in info["reasons"].items()
                                                     if k != "rule")]
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "model_comparison.md").write_text("\n".join(lines) + "\n")
    (config.REPORTS_DIR / "champion.json").write_text(json.dumps(
        {"champion": info["champion"], **{f"{n}_{k}": v for n, m in info["metrics"].items()
                                          for k, v in m.items() if v is not None}}, indent=2, default=float))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
