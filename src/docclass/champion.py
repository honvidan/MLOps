"""Stage `select`: so sánh champion / challenger công bằng, xét độ trễ theo ngữ cảnh phần cứng,
đăng ký MLflow Model Registry, chọn model phục vụ.

Luật chọn (mục `select` của params.yaml):
1. Kiểm tra tính đối xứng dữ liệu huấn luyện (`train_rows`) giữa các ứng viên để đảm bảo so sánh công bằng.
2. Áp ngưỡng độ trễ p95 (single-doc, batch_size=1) phù hợp thiết bị đo (`max_latency_p95_ms` cho CPU,
   `max_latency_p95_ms_cuda` cho GPU), hoặc đo lại trực tiếp trên thiết bị phục vụ đích khi bật
   `rebenchmark_on_select: true`.
3. Trong các model đạt `val_macro_f1 >= min_val_macro_f1` và đạt ngưỡng độ trễ, model có `metric`
   (mặc định `val_macro_f1` trên toàn bộ tập validation) cao nhất là `champion`, tốt nhì là `challenger`.
"""
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

import mlflow

from docclass import config
from docclass.evaluate import latency_context, latency_ms
from docclass.model_io import is_trained, load_model, model_dir, read_champion, read_metadata, write_champion
from docclass.params import load_params

log = logging.getLogger(__name__)
COLS = ["val_macro_f1", "test_accuracy", "test_macro_f1", "test_ece", "temperature", "ood_auroc", "ood_fpr95",
        "test_coverage", "test_selective_accuracy", "latency_p50_ms", "latency_p95_ms", "throughput_docs_per_s",
        "train_time_s", "model_size_mb"]


def decide(candidates: dict[str, dict], metric: str = "val_macro_f1", max_latency_p95_ms: float = 300,
           min_val_macro_f1: float = 0.8, max_latency_p95_ms_cuda: float | None = None,
           devices: dict[str, str] | None = None,
           train_rows: dict[str, int] | None = None) -> tuple[str, str | None, dict]:
    """Trả về (champion, challenger, lý do) từ {tên: metrics} kèm kiểm tra ngữ cảnh phần cứng & dữ liệu."""
    reasons: dict[str, str] = {}
    eligible = []
    devices = devices or {}
    for name, m in candidates.items():
        why = []
        dev = devices.get(name, "cpu")
        lat_budget = (max_latency_p95_ms_cuda
                      if (dev == "cuda" and max_latency_p95_ms_cuda is not None)
                      else max_latency_p95_ms)
        if m.get("val_macro_f1", 0) < min_val_macro_f1:
            why.append(f"val_macro_f1 {m.get('val_macro_f1', 0):.4f} < {min_val_macro_f1}")
        if m.get("latency_p95_ms", 0) > lat_budget:
            why.append(f"p95({dev}, bs=1) {m.get('latency_p95_ms', 0):.1f}ms > {lat_budget}ms")
        reasons[name] = "; ".join(why) or f"đủ điều kiện (device={dev}, budget<={lat_budget}ms)"
        if not why:
            eligible.append(name)
    if train_rows and len(train_rows) >= 2:
        unique_rows = set(train_rows.values())
        reasons["data_symmetry"] = (
            f"đối xứng ({next(iter(unique_rows))} bài train)"
            if len(unique_rows) == 1
            else f"cảnh báo lệch kích thước train {train_rows}"
        )
    pool = eligible or list(candidates)
    ranked = sorted(pool, key=lambda n: candidates[n].get(metric, 0), reverse=True)
    champion = ranked[0]
    # Challenger là model tốt nhất còn lại (ưu tiên model đủ điều kiện)
    rest = sorted((n for n in candidates if n != champion),
                  key=lambda n: (n in eligible, candidates[n].get(metric, 0)), reverse=True)
    challenger = rest[0] if rest else None
    reasons["rule"] = (f"cao nhất {metric} trong các model đủ điều kiện (val_macro_f1 >= {min_val_macro_f1}, "
                       f"p95_cpu <= {max_latency_p95_ms}ms"
                       + (f", p95_cuda <= {max_latency_p95_ms_cuda}ms" if max_latency_p95_ms_cuda else "")
                       + ")" + ("" if eligible else "; không model nào đủ điều kiện"))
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
        for k in ("val_macro_f1", "test_accuracy", "latency_p95_ms", "test_ece"):
            if k in meta.get("metrics", {}) and meta["metrics"][k] is not None:
                client.set_model_version_tag(reg, version, k, f"{meta['metrics'][k]:.4f}")
        client.set_model_version_tag(reg, version, "ood_threshold", f"{meta['ood_threshold']:.4f}")
        client.set_model_version_tag(reg, version, "temperature", f"{meta.get('temperature', 1.0):.4f}")
    client.set_registered_model_alias(reg, alias, version)
    return str(version)


def _maybe_rebenchmark(names: list[str], metas: dict[str, dict], models_dir: Path | None) -> None:
    """Đo lại độ trễ trực tiếp trên máy phục vụ đích (vd. model train trên Colab GPU nhưng deploy trên CPU)."""
    from docclass.training import eval_sets

    texts = eval_sets()[2]["text"].head(256).tolist()
    for name in names:
        try:
            mdl, _ = load_model(name, models_dir)
            metas[name].setdefault("metrics", {}).update(latency_ms(mdl, texts, repeats=30))
            metas[name]["latency_context"] = latency_context(mdl)
        except Exception as exc:
            log.warning("Rebenchmark skipped for %s: %s", name, exc)


def run(models_dir: Path | None = None, use_registry: bool = True) -> dict:
    p = load_params("select")
    names = [n for n in config.MODEL_NAMES if is_trained(n, models_dir)]
    if not names:
        raise FileNotFoundError("Chưa có model nào được train")
    metas = {n: read_metadata(n, models_dir) for n in names}
    if p.get("rebenchmark_on_select", False):
        _maybe_rebenchmark(names, metas, models_dir)
    devices = {n: str((metas[n].get("latency_context") or {}).get("device") or metas[n].get("device") or "cpu")
               for n in names}
    train_rows = {n: int(metas[n]["train_rows"]) for n in names if "train_rows" in metas[n]}
    champion, challenger, reasons = decide(
        {n: m["metrics"] for n, m in metas.items()},
        p.get("metric", "val_macro_f1"),
        p.get("max_latency_p95_ms", 300),
        p.get("min_val_macro_f1", 0.8),
        max_latency_p95_ms_cuda=p.get("max_latency_p95_ms_cuda"),
        devices=devices,
        train_rows=train_rows,
    )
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
    info = {
        "champion": champion,
        "challenger": challenger,
        "registered_model": config.REGISTERED_MODEL_NAME,
        "versions": {n: v for n, v in versions.items() if v},
        "model_uris": {n: metas[n].get("model_uri") for n in names if versions.get(n)},
        "train_rows": train_rows,
        "latency_devices": devices,
        "reasons": reasons,
        "base_checkpoints": {n: metas[n]["base_checkpoint"] for n in names if metas[n].get("base_checkpoint")},
        "decided_at": datetime.now(timezone.utc).isoformat(),
        "metrics": {n: {c: metas[n]["metrics"].get(c) for c in COLS} for n in names},
    }
    write_champion(info, models_dir)
    root = Path(models_dir or config.MODELS_DIR)
    shutil.copy(model_dir(champion, models_dir) / "reference_stats.json", root / "reference_stats.json")
    write_comparison(info)
    print(f"==> champion: {champion} (v{versions.get(champion, 'local')}), challenger: {challenger}")
    return info


def write_comparison(info: dict) -> None:
    lines = ["# So sánh model (champion / challenger)", "",
             f"Luật: {info['reasons']['rule']}.", ""]
    if "data_symmetry" in info["reasons"]:
        lines += [f"Kiểm tra đối xứng dữ liệu train: **{info['reasons']['data_symmetry']}**.", ""]
    lines += ["| Model | Vai trò | Train rows | Device | " + " | ".join(COLS) + " |",
              "|---" * (len(COLS) + 4) + "|"]
    for n, m in info["metrics"].items():
        role = "**champion**" if n == info["champion"] else "challenger" if n == info["challenger"] else ""
        tr = str(info.get("train_rows", {}).get(n, "-"))
        dev = str(info.get("latency_devices", {}).get(n, "cpu"))

        def fmt(v):
            return "-" if v is None else (f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}")

        base = info.get("base_checkpoints", {}).get(n)
        shown = f"{n} ({base})" if base and base != n else n
        lines.append(f"| {shown} | {role} | {tr} | {dev} | " + " | ".join(fmt(m.get(c)) for c in COLS) + " |")
    lines += ["", "Điều kiện từng model: " + "; ".join(f"{k}: {v}" for k, v in info["reasons"].items()
                                                       if k not in ("rule", "data_symmetry"))]
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "model_comparison.md").write_text("\n".join(lines) + "\n")
    (config.REPORTS_DIR / "champion.json").write_text(json.dumps(
        {"champion": info["champion"], **{f"{n}_{k}": v for n, m in info["metrics"].items()
                                          for k, v in m.items() if v is not None}}, indent=2, default=float))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
