"""Continuous training: retrain champion với feedback, so sánh challenger vs champion, chỉ thay khi tốt hơn.

Kích hoạt bởi (xem docclass.scheduler):
- feedback: đủ `retrain.min_feedback` nhãn sửa mới,
- drift: API báo drift (PSI/JS vượt ngưỡng) và có ít nhất `retrain.min_feedback_on_drift` nhãn mới,
- manual / schedule: `--force`.

Luồng:
1. Lấy feedback chưa dùng (đã che PII). 80% đưa vào train, 20% giữ lại để đánh giá.
2. Challenger cùng loại với champion:
   - baseline: fit lại TF-IDF + LogReg trên train gốc + feedback (nhân bản `feedback_weight` lần);
   - distilbert: fine-tune tiếp TỪ champion trên feedback + `replay_sample` bài gốc (chống quên).
3. Chấm cả hai trên cùng tập test cố định (bỏ các bài đã có feedback) và phần feedback giữ lại.
4. Promote nếu: macro-F1 test của challenger >= champion - tolerance VÀ accuracy feedback không giảm.
   Promote = bản cũ chuyển vào models/archive/, đăng ký MLflow, alias `champion`; nếu không, alias `challenger`.
5. Gọi /admin/reload của API (nếu có --reload-url) để nạp model mới không cần restart.

    python -m docclass.retrain --force
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from docclass import config
from docclass.data import stratified_sample
from docclass.evaluate import classification_metrics
from docclass.feedback import FeedbackStore
from docclass.model_io import champion_name, load_model, model_dir, read_champion, write_champion
from docclass.models import build_baseline
from docclass.params import load_params
from docclass.training import eval_sets, evaluate_model, save_model_metadata, setup_mlflow

log = logging.getLogger(__name__)


def _accuracy(model, df: pd.DataFrame) -> float | None:
    if df is None or df.empty:
        return None
    pred = model.predict(df["text"].tolist())
    return float((np.asarray(pred) == df["correct_label"].to_numpy()).mean())


def train_challenger(name: str, meta: dict, train: pd.DataFrame, fb_train: pd.DataFrame, p: dict,
                     out: Path):
    """Train challenger cùng loại với champion, lưu vào `out` (chưa thay champion)."""
    if out.exists():
        shutil.rmtree(out)
    weight = int(p.get("feedback_weight", 3))
    extra = pd.DataFrame({"text": np.repeat(fb_train["text"].to_numpy(), weight),
                          "label": np.repeat(fb_train["correct_label"].to_numpy(), weight)})
    if name == "baseline":
        params = meta.get("params") or load_params("baseline")
        aug = pd.concat([train[["text", "label"]], extra], ignore_index=True)
        model = build_baseline(**params).fit(aug["text"].tolist(), aug["label"].tolist())
        out.mkdir(parents=True)
        joblib.dump(model, out / "model.joblib")
        return model, params
    from docclass.transformer import fine_tune
    params = {**load_params("distilbert"), **(meta.get("params") or {})}
    params.update(checkpoint=str(model_dir(name)), epochs=int(p.get("epochs", 1)))
    replay = stratified_sample(train, p.get("replay_sample", 4000))
    aug = pd.concat([replay[["text", "label"]], extra], ignore_index=True)
    model = fine_tune(aug["text"].tolist(), aug["label"].tolist(), list(config.LABELS), **params)
    model.save(out)
    return model, params


def run(min_feedback: int | None = None, force: bool = False, trigger: str = "manual",
        store: FeedbackStore | None = None, register: bool = True, reload_url: str | None = None,
        train_sample: int | None = None, drift: dict | None = None, **overrides) -> dict:
    p = {**load_params("retrain"), **{k: v for k, v in overrides.items() if v is not None}}
    store = store or FeedbackStore()
    fb = store.to_frame(only_unused=True)
    need = min_feedback if min_feedback is not None else (
        p.get("min_feedback_on_drift", 10) if trigger == "drift" else p.get("min_feedback", 50))
    if len(fb) < need and not force:
        return {"status": "skipped", "trigger": trigger,
                "reason": f"chỉ có {len(fb)} feedback mới (< {need})"}

    name = champion_name()
    champion, meta = load_model(name)
    train, val, test = eval_sets(train_sample)
    # Văn bản đã có feedback không được nằm trong tập đánh giá (tránh leakage khi so sánh)
    test = test[~test["text"].isin(set(fb["text"]))].reset_index(drop=True)
    if len(fb) >= 10:
        fb_train, fb_hold = train_test_split(fb, test_size=0.2, random_state=config.RANDOM_STATE)
    else:
        fb_train, fb_hold = fb, fb.iloc[0:0]

    cand_dir = config.MODELS_DIR / ".candidate" / name
    challenger, params = train_challenger(name, meta, train, fb_train, p, cand_dir)

    def score(model):
        prob = model.predict_proba(test["text"].tolist())
        m = classification_metrics(test["label"], prob, model.classes_)
        return {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
                "feedback_accuracy": _accuracy(model, fb_hold)}

    s_champ, s_chal = score(champion), score(challenger)
    tol = float(p.get("tolerance", 0.005))
    better_f1 = s_chal["test_macro_f1"] >= s_champ["test_macro_f1"] - tol
    fb_ok = s_champ["feedback_accuracy"] is None or s_chal["feedback_accuracy"] >= s_champ["feedback_accuracy"]
    promote = bool(better_f1 and fb_ok)
    decision = {"status": "promoted" if promote else "rejected", "trigger": trigger, "model_name": name,
                "feedback_used": int(len(fb_train)), "feedback_holdout": int(len(fb_hold)),
                "champion": s_champ, "challenger": s_chal, "drift": drift or {},
                "rule": f"macro_f1 >= champion - {tol} và feedback_accuracy không giảm",
                "at": datetime.now(timezone.utc).isoformat()}

    setup_mlflow()
    version = str(meta.get("version", "local"))
    with mlflow.start_run(run_name=f"retrain_{name}") as run_:
        mlflow.set_tags({"model_family": name, "stage": "retrain", "trigger": trigger,
                         "decision": decision["status"]})
        mlflow.log_params({"model_type": name, "trigger": trigger, "feedback_rows": len(fb_train),
                           "feedback_weight": p.get("feedback_weight"), "base_version": version})
        mlflow.log_metrics({f"challenger_{k}": v for k, v in s_chal.items() if v is not None})
        mlflow.log_metrics({f"champion_{k}": v for k, v in s_champ.items() if v is not None})
        mlflow.log_metrics({f"drift_{k}": float(v) for k, v in (drift or {}).items()
                            if isinstance(v, (int, float))})
        uri = None
        if register:
            if name == "baseline":
                from docclass.train_baseline import log_sklearn_model
                uri = log_sklearn_model(challenger).model_uri
            else:
                from docclass.transformer import log_pyfunc_model
                uri = log_pyfunc_model(cand_dir).model_uri
        new_version = None
        if uri:
            try:
                client = mlflow.MlflowClient()
                mv = mlflow.register_model(uri, config.REGISTERED_MODEL_NAME,
                                           tags={"model_name": name, "trigger": trigger})
                client.set_registered_model_alias(config.REGISTERED_MODEL_NAME,
                                                  "champion" if promote else "challenger", mv.version)
                new_version = str(mv.version)
            except Exception as exc:
                log.warning("Model registry skipped: %s", exc)

        if promote:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            archive = config.MODELS_DIR / "archive" / f"{name}_v{version}_{stamp}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(model_dir(name)), archive)
            shutil.move(str(cand_dir), model_dir(name))
            metrics, threshold, p_val, _ = evaluate_model(challenger, val, test, latency_repeats=20)
            metrics.update({k: v for k, v in s_chal.items() if v is not None})
            mlflow.log_metrics({f"promoted_{k}": v for k, v in metrics.items()})
            version = new_version or f"{version}+retrain{stamp}"
            save_model_metadata(model_dir(name), challenger, name, run_.info.run_id, uri, threshold, metrics,
                                params, train, p_val, write_report=False,
                                extra={"version": version, "retrained_from": meta.get("version"),
                                       "feedback_rows": int(len(fb_train)), "trigger": trigger})
            shutil.copy(model_dir(name) / "reference_stats.json", config.MODELS_DIR / "reference_stats.json")
            info = read_champion() or {"champion": name}
            info.setdefault("versions", {})[name] = version
            info.setdefault("model_uris", {})[name] = uri
            info["last_retrain"] = decision["at"]
            write_champion(info)
            store.mark_used(fb_train["id"].tolist())
            decision["new_version"] = version
            if reload_url:
                decision["api_reloaded"] = reload_api(reload_url)
        else:
            shutil.rmtree(cand_dir, ignore_errors=True)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "last_retrain.json").write_text(json.dumps(decision, indent=2))
    return decision


def reload_api(url: str):
    try:
        headers = {"X-Admin-Token": os.environ["ADMIN_TOKEN"]} if os.getenv("ADMIN_TOKEN") else {}
        urllib.request.urlopen(urllib.request.Request(url, method="POST", headers=headers), timeout=120)
        return True
    except Exception as exc:
        return f"failed: {exc}"


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-feedback", type=int, default=None)
    ap.add_argument("--feedback-weight", type=int, default=None)
    ap.add_argument("--tolerance", type=float, default=None)
    ap.add_argument("--train-sample", type=int, default=None, help="chỉ dùng N bài train gốc (chạy nhanh)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--trigger", default="manual", choices=["manual", "feedback", "drift", "schedule"])
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--reload-url", default=None, help="vd: http://localhost:8000/admin/reload")
    a = ap.parse_args()
    print(json.dumps(run(a.min_feedback, a.force, a.trigger, register=not a.no_register, reload_url=a.reload_url,
                         train_sample=a.train_sample, feedback_weight=a.feedback_weight, tolerance=a.tolerance),
                     indent=2))


if __name__ == "__main__":
    main()
