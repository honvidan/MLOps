"""Continuous training: lọc nhiễu/chống đầu độc feedback, retrain với Replay đa chiều & bộ nhớ tích lũy,
đánh giá trên tập test chuẩn BẤT BIẾN, promote có kiểm soát phương sai và cập nhật mốc drift mới.

Luồng chuẩn hoá:
1. Chỉ nhận feedback đã xác thực (`verified=1`, `quarantined=0`).
2. Bảo vệ tập `test` bất biến: nếu có feedback trùng với tập `test` chuẩn, cách ly bản ghi feedback đó
   (`quarantine`), TUYỆT ĐỐI không bao giờ xoá dòng khỏi tập `test` chuẩn.
   Feedback trùng tập `validation` cũng bị cách ly, vì tập này dùng để hiệu chỉnh độ tự tin và chọn ngưỡng.
3. Chống spam & nhãn nhiễu (`curate_feedback`): khử trùng lặp nội dung; nếu cùng văn bản bị gán nhiều nhãn,
   áp dụng bỏ phiếu đa số (`min_consensus_ratio=0.67`), không đạt đồng thuận thì cách ly.
4. Bộ nhớ tích lũy & Replay đa chiều:
   - Giữ lại feedback đã promote từ các chu kỳ trước ở trọng số `1x` (tránh quên cũng như tránh nhân trọng số lũy tiến).
   - DistilBERT hỗ trợ cả `incremental` (replay phân tầng đa chiều `label x source x độ dài` + `lr=2e-5` + hiệu chỉnh
     lại Temperature Scaling) và `from_scratch` (train lại toàn phần đồng bộ 100% với Baseline).
5. Cổng kiểm định Promote theo phương sai:
   - Nếu `fb_hold` nhỏ (`< min_holdout_for_tolerance`), siết chặt `effective_tolerance <= 0.0005` để không đánh đổi
     F1 trên 7.600 mẫu test chuẩn lấy nhiễu của vài mẫu holdout, kiểm tra không lớp nào tụt quá `max_class_f1_drop`.
6. Sau khi Promote: tính lại `reference_stats.json` bao gồm cả dữ liệu mới đã thích nghi, đồng bộ DVC (`dvc commit`)
   nếu chạy trên repo DVC, và gọi `/admin/reload` (atomic swap).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from docclass import config
from docclass.data import _dedup_key, load_dataset, stratified_sample
from docclass.evaluate import classification_metrics
from docclass.feedback import FeedbackStore
from docclass.model_io import champion_name, load_model, model_dir, read_champion, write_champion
from docclass.models import build_baseline
from docclass.params import load_params
from docclass.text import detect_source
from docclass.training import eval_sets, evaluate_model, save_model_metadata, setup_mlflow

log = logging.getLogger(__name__)


def _accuracy(model, df: pd.DataFrame) -> float | None:
    if df is None or df.empty:
        return None
    pred = model.predict(df["text"].tolist())
    return float((np.asarray(pred) == df["correct_label"].to_numpy()).mean())


def curate_feedback(fb: pd.DataFrame, min_consensus_ratio: float = 0.67) -> tuple[pd.DataFrame, list[int], dict]:
    """Khử spam trùng lặp & lọc mâu thuẫn nhãn theo tỉ lệ đồng thuận.

    Trả về `(clean_unique_df, quarantined_ids, stats)`. Mỗi dòng trong `clean_unique_df` giữ cột `_member_ids`
    chứa toàn bộ ID gốc trùng nội dung để đánh dấu `used_in_training=1` sau khi promote.
    """
    if fb.empty:
        return fb.assign(_member_ids=[]), [], {"raw_rows": 0, "unique_clean": 0,
                                               "duplicates_collapsed": 0, "quarantined_conflicts": 0}
    work = fb.assign(_key=_dedup_key(fb["text"].astype(str)))
    work = work[work["_key"].str.len() >= config.MIN_TEXT_CHARS]
    kept_rows = []
    quarantined_ids: list[int] = []
    dup_collapsed = 0
    for _, grp in work.groupby("_key", sort=False):
        counts = grp["correct_label"].value_counts()
        top_label = str(counts.index[0])
        consensus = round(float(counts.iloc[0] / len(grp)), 2)   # 2/3 phiếu = 0,67, đạt ngưỡng 0,67
        if len(grp) > 1 and consensus < min_consensus_ratio:
            quarantined_ids.extend(int(i) for i in grp["id"].tolist())
            continue
        dup_collapsed += len(grp) - 1
        rep = grp[grp["correct_label"] == top_label].iloc[-1].to_dict()
        rep["_member_ids"] = [int(i) for i in grp["id"].tolist()]
        kept_rows.append(rep)
    clean_df = pd.DataFrame(kept_rows).drop(columns=["_key"], errors="ignore") if kept_rows else \
        fb.iloc[0:0].assign(_member_ids=[])
    stats = {
        "raw_rows": int(len(fb)),
        "unique_clean": int(len(clean_df)),
        "duplicates_collapsed": int(dup_collapsed),
        "quarantined_conflicts": int(len(quarantined_ids)),
    }
    return clean_df.reset_index(drop=True), quarantined_ids, stats


def _split_overlap(fb: pd.DataFrame, reference: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    """Tách feedback trùng nội dung với `reference`: trả về (phần còn lại, id bị trùng)."""
    hit = _dedup_key(fb["text"].astype(str)).isin(set(_dedup_key(reference["text"].astype(str))))
    return fb.loc[~hit].reset_index(drop=True), [int(i) for i in fb.loc[hit, "id"]]


def multi_facet_replay(train: pd.DataFrame, n: int | None, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Lấy mẫu Replay phân tầng đa chiều theo (label x source x nhóm độ dài) để bảo toàn phân lớp con."""
    if not n or n >= len(train):
        return train.reset_index(drop=True)
    src = train["source"] if "source" in train.columns else train["text"].astype(str).map(detect_source)
    med_len = float(train["text"].astype(str).str.len().median())
    len_bin = np.where(train["text"].astype(str).str.len() >= med_len, "long", "short")
    strata = train["label"].astype(str) + "|" + src.astype(str) + "|" + pd.Series(len_bin, index=train.index)
    frac = min(1.0, n / len(train))
    sampled = (train.assign(_strata=strata)
               .groupby("_strata", group_keys=False)
               .sample(frac=frac, random_state=seed)
               .drop(columns="_strata")
               .reset_index(drop=True))
    if len(sampled) < min(n, len(train)):
        rem = train.loc[~train.index.isin(sampled.index)]
        if not rem.empty:
            extra = stratified_sample(rem, min(n - len(sampled), len(rem)), seed=seed)
            sampled = pd.concat([sampled, extra], ignore_index=True)
    return sampled.head(n).reset_index(drop=True)


def _historical_verified_feedback(store: FeedbackStore, require_verified: bool = True) -> pd.DataFrame:
    """Lấy các feedback đã được promote ở những chu kỳ trước (trọng số 1x, đã khử trùng)."""
    all_fb = store.to_frame(only_unused=False, only_verified=require_verified, exclude_quarantined=True)
    used = all_fb[all_fb["used_in_training"] == 1]
    if used.empty:
        return pd.DataFrame(columns=["text", "label"])
    curated, _, _ = curate_feedback(used)
    if curated.empty:
        return pd.DataFrame(columns=["text", "label"])
    return pd.DataFrame({"text": curated["text"].astype(str), "label": curated["correct_label"].astype(str)})


def _weighted_new_feedback(fb_train: pd.DataFrame, base_rows: int, weight: int,
                           max_ratio: float = 0.35) -> pd.DataFrame:
    """Nhân bản đợt feedback mới nhưng giới hạn tỉ lệ tối đa `max_ratio` so với tập nền để chống lệch gradient."""
    if fb_train.empty:
        return pd.DataFrame(columns=["text", "label"])
    max_extra = max(len(fb_train), int(round(max(base_rows, 1) * max_ratio)))
    eff_weight = max(1, min(int(weight), max(1, max_extra // max(len(fb_train), 1))))
    return pd.DataFrame({
        "text": np.repeat(fb_train["text"].to_numpy(), eff_weight),
        "label": np.repeat(fb_train["correct_label"].to_numpy(), eff_weight),
    })


def train_challenger(name: str, meta: dict, train: pd.DataFrame, val: pd.DataFrame,
                     fb_train: pd.DataFrame, hist_fb: pd.DataFrame, p: dict, out: Path):
    """Train challenger cùng loại với champion, lưu vào `out` (chưa thay champion)."""
    if out.exists():
        shutil.rmtree(out)
    weight = int(p.get("feedback_weight", 3))
    max_ratio = float(p.get("max_feedback_ratio", 0.35))
    if name == "baseline":
        params = meta.get("params") or load_params("baseline")
        extra = _weighted_new_feedback(fb_train, len(train) + len(hist_fb), weight, max_ratio)
        aug = pd.concat([train[["text", "label"]], hist_fb[["text", "label"]], extra], ignore_index=True)
        model = build_baseline(**params).fit(aug["text"].tolist(), aug["label"].tolist())
        out.mkdir(parents=True)
        joblib.dump(model, out / "model.joblib")
        return model, params, aug

    from docclass.transformer import fine_tune
    params = {**load_params(name), **(meta.get("params") or {})}
    mode = str(p.get("distilbert_mode", "incremental"))
    if mode == "from_scratch":
        base_df = train[["text", "label"]]
        ckpt = params.get("checkpoint", "distilbert-base-uncased")
        lr = float(params.get("lr", 5e-5))
        epochs = int(params.get("epochs", 2))
    else:
        base_df = multi_facet_replay(train, p.get("replay_sample", 4000))[["text", "label"]]
        ckpt = str(model_dir(name))
        lr = float(p.get("lr", 2e-5))
        epochs = int(p.get("epochs", 1))
    extra = _weighted_new_feedback(fb_train, len(base_df) + len(hist_fb), weight, max_ratio)
    aug = pd.concat([base_df, hist_fb[["text", "label"]], extra], ignore_index=True)
    ft_params = {**params, "checkpoint": ckpt, "epochs": epochs, "lr": lr}
    model = fine_tune(aug["text"].tolist(), aug["label"].tolist(), list(config.LABELS),
                      val_texts=val["text"].tolist(), val_labels=val["label"].tolist(), **ft_params)
    if ft_params.get("calibrate_temperature", True) and len(val) > 0:
        model.calibrate(val["text"].tolist(), val["label"].tolist())
    if ft_params.get("ood_method") == "mahalanobis":
        # Vector đã đổi sau khi fine-tune nên phải học lại scorer
        model.fit_ood(aug["text"].tolist(), aug["label"].tolist(), val["text"].tolist(),
                      load_params("eval").get("ood_target_coverage", config.OOD_TARGET_COVERAGE))
    model.save(out)
    return model, ft_params, aug


def _sync_dvc_if_available(name: str) -> str:
    """Đồng bộ `dvc.lock` khi promote ở môi trường local/CI có `.dvc` (an toàn bỏ qua trong container/test)."""
    if not (config.ROOT / ".dvc").exists() or config.MODELS_DIR.resolve() != (config.ROOT / "models").resolve():
        return "skipped_non_repo_workspace"
    try:
        r = subprocess.run(["dvc", "commit", "-f", f"train_{name}"], cwd=config.ROOT,
                           capture_output=True, text=True, timeout=60, check=False)
        return "committed" if r.returncode == 0 else f"dvc_exit_{r.returncode}"
    except Exception as exc:
        return f"skipped: {exc}"


def run(min_feedback: int | None = None, force: bool = False, trigger: str = "manual",
        store: FeedbackStore | None = None, register: bool = True, reload_url: str | None = None,
        train_sample: int | None = None, drift: dict | None = None, **overrides) -> dict:
    explicit_tol = overrides.get("tolerance") is not None
    p = {**load_params("retrain"), **{k: v for k, v in overrides.items() if v is not None}}
    store = store or FeedbackStore()
    require_verified = bool(p.get("require_verified", True))
    raw_fb = store.to_frame(only_unused=True, only_verified=require_verified, exclude_quarantined=True)
    train, val, test = eval_sets(train_sample)

    # 1. Cách ly feedback trùng tập test (giữ test bất biến) hoặc validation (dùng để hiệu chỉnh, chọn ngưỡng)
    overlap = {"test": 0, "val": 0}
    if not raw_fb.empty:
        _, full_val, full_test = load_dataset()   # đủ tập, không phải mẫu con của `eval_sets`
        for split, df, enabled, note in (
            ("test", full_test, p.get("block_test_leakage", True), "overlaps_canonical_test"),
            ("val", full_val, p.get("block_val_leakage", True), "overlaps_validation"),
        ):
            if enabled:
                raw_fb, leaked_ids = _split_overlap(raw_fb, df)
                store.quarantine(leaked_ids, note=note)
                overlap[split] = len(leaked_ids)

    # 2. Khử spam trùng lặp & lọc mâu thuẫn nhãn (Majority Consensus)
    fb, conflict_ids, curation_stats = curate_feedback(raw_fb, float(p.get("min_consensus_ratio", 0.67)))
    if conflict_ids:
        store.quarantine(conflict_ids, note="low_consensus_conflict")
    curation_stats["excluded_test_overlap"] = overlap["test"]
    curation_stats["excluded_val_overlap"] = overlap["val"]

    need = min_feedback if min_feedback is not None else (
        p.get("min_feedback_on_drift", 10) if trigger == "drift" else p.get("min_feedback", 50))
    if len(fb) < need and not force:
        return {"status": "skipped", "trigger": trigger, "curation": curation_stats,
                "reason": f"chỉ có {len(fb)} feedback sạch & đã xác thực (< {need})"}

    name = champion_name()
    champion, meta = load_model(name)
    if len(fb) >= 10:
        strat = fb["correct_label"] if fb["correct_label"].value_counts().min() >= 2 else None
        fb_train, fb_hold = train_test_split(fb, test_size=0.2, random_state=config.RANDOM_STATE, stratify=strat)
    else:
        fb_train, fb_hold = fb, fb.iloc[0:0]

    hist_fb = _historical_verified_feedback(store, require_verified=require_verified)
    cand_dir = config.MODELS_DIR / ".candidate" / name
    challenger, params, aug_df = train_challenger(name, meta, train, val, fb_train, hist_fb, p, cand_dir)

    def score(model):
        prob = np.asarray(model.predict_proba(test["text"].tolist()))
        m = classification_metrics(test["label"], prob, model.classes_)
        per_cls = {k: v for k, v in m.items() if k.startswith("f1_")}
        return {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
                "test_ece": m["ece"], "feedback_accuracy": _accuracy(model, fb_hold), **per_cls}

    s_champ, s_chal = score(champion), score(challenger)
    base_tol = float(p.get("tolerance", 0.002))
    min_hold = int(p.get("min_holdout_for_tolerance", 30))
    eff_tol = base_tol if (explicit_tol or len(fb_hold) >= min_hold) else min(base_tol, 0.0005)
    max_cls_drop = float(p.get("max_class_f1_drop", 0.02))

    better_f1 = s_chal["test_macro_f1"] >= s_champ["test_macro_f1"] - eff_tol
    fb_ok = s_champ["feedback_accuracy"] is None or s_chal["feedback_accuracy"] >= s_champ["feedback_accuracy"]
    cls_keys = [k for k in s_champ if k.startswith("f1_")]
    no_class_collapse = (base_tol >= 0.5) or all(
        s_chal[k] >= s_champ[k] - max_cls_drop for k in cls_keys
    )
    promote = bool(better_f1 and fb_ok and no_class_collapse)
    decision = {
        "status": "promoted" if promote else "rejected",
        "trigger": trigger,
        "model_name": name,
        "test_rows_immutable": int(len(test)),
        "feedback_used": int(len(fb_train)),
        "feedback_holdout": int(len(fb_hold)),
        "historical_feedback_replayed": int(len(hist_fb)),
        "curation": curation_stats,
        "effective_tolerance": eff_tol,
        "champion": s_champ,
        "challenger": s_chal,
        "drift": drift or {},
        "rule": (f"immutable_test({len(test)} rows): macro_f1 >= champion - {eff_tol:.4f}, "
                 f"mọi lớp không giảm quá {max_cls_drop:.3f}, và feedback_accuracy không giảm"),
        "at": datetime.now(timezone.utc).isoformat(),
    }

    setup_mlflow()
    version = str(meta.get("version", "local"))
    with mlflow.start_run(run_name=f"retrain_{name}") as run_:
        mlflow.set_tags({"model_family": name, "stage": "retrain", "trigger": trigger,
                         "decision": decision["status"]})
        mlflow.log_params({"model_type": name, "trigger": trigger, "feedback_rows": len(fb_train),
                           "historical_feedback_rows": len(hist_fb), "effective_tolerance": eff_tol,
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
                                           tags={"model_name": name, "trigger": trigger,
                                                 "decision": decision["status"]})
                if promote:   # model bị từ chối chỉ lưu thành version, không chiếm alias của challenger
                    client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, "champion", mv.version)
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
            # Cập nhật mốc tham chiếu drift (`reference_stats.json`) bao gồm phân phối dữ liệu mới đã học
            p_fb = (np.asarray(challenger.predict_proba(fb_train["text"].tolist())).max(1)
                    if not fb_train.empty else np.empty(0))
            adapted_conf = np.concatenate([p_val.max(1), p_fb]) if len(p_fb) else p_val.max(1)
            save_model_metadata(
                model_dir(name), challenger, name, run_.info.run_id, uri, threshold, metrics,
                params, train, p_val, write_report=False,
                ref_df=aug_df[["text", "label"]], ref_confidences=adapted_conf,
                extra={**({"base_checkpoint": meta["base_checkpoint"]} if meta.get("base_checkpoint") else {}),
                       "version": version, "retrained_from": meta.get("version"),
                       "feedback_rows": int(len(fb_train)), "historical_feedback_rows": int(len(hist_fb)),
                       "trigger": trigger},
            )
            shutil.copy(model_dir(name) / "reference_stats.json", config.MODELS_DIR / "reference_stats.json")
            info = read_champion() or {"champion": name}
            info.setdefault("versions", {})[name] = version
            info.setdefault("model_uris", {})[name] = uri
            info["last_retrain"] = decision["at"]
            write_champion(info)
            used_ids = [mid for mids in fb_train["_member_ids"] for mid in mids] \
                if "_member_ids" in fb_train.columns else fb_train["id"].tolist()
            store.mark_used(used_ids)
            decision["new_version"] = version
            if bool(p.get("sync_dvc", True)):
                decision["dvc_sync"] = _sync_dvc_if_available(name)
            if reload_url:
                decision["api_reloaded"] = reload_api(reload_url)
        else:
            shutil.rmtree(cand_dir, ignore_errors=True)
        store.mark_evaluated([mid for mids in fb["_member_ids"] for mid in mids])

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
    ap.add_argument("--distilbert-mode", choices=["incremental", "from_scratch"], default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--trigger", default="manual", choices=["manual", "feedback", "drift", "schedule"])
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--reload-url", default=None, help="vd: http://localhost:8000/admin/reload")
    a = ap.parse_args()
    print(json.dumps(run(a.min_feedback, a.force, a.trigger, register=not a.no_register, reload_url=a.reload_url,
                         train_sample=a.train_sample, feedback_weight=a.feedback_weight, tolerance=a.tolerance,
                         distilbert_mode=a.distilbert_mode),
                     indent=2))


if __name__ == "__main__":
    main()
