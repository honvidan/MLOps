"""Phân tích bias / fairness cho bộ phân loại văn bản -> reports/fairness.md

1. Theo chủ đề: precision/recall/F1 từng lớp, chênh lệch recall lớn nhất giữa các lớp.
2. Theo nguồn tin (Reuters, AP, AFP, ...): accuracy, macro-F1, tỉ lệ bị đẩy sang "unknown".
3. Counterfactual: thay từ nhạy cảm (giới tính, quốc gia/khu vực) trong văn bản và đo tỉ lệ
   đổi nhãn. Model công bằng không nên đổi chủ đề chỉ vì đổi "he" thành "she" hay "Iraq" thành "France".
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from docclass import config
from docclass.predictor import Predictor

GENDER_SWAPS = {"he": "she", "him": "her", "his": "her", "man": "woman", "men": "women",
                "mr": "ms", "boy": "girl", "father": "mother", "son": "daughter", "king": "queen"}
REGION_TERMS = ["Iraq", "France", "Vietnam", "Nigeria", "Brazil", "China", "the United States", "India"]
_REGION_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in REGION_TERMS) + r")\b")
GAP_WARN = 0.05


def _swap_gender(text: str) -> str:
    def rep(m):
        w = m.group()
        new = GENDER_SWAPS.get(w.lower())
        if new is None:
            inv = {v: k for k, v in GENDER_SWAPS.items()}
            new = inv.get(w.lower(), w.lower())
        return new.capitalize() if w[0].isupper() else new
    keys = set(GENDER_SWAPS) | set(GENDER_SWAPS.values())
    return re.sub(r"\b(" + "|".join(sorted(keys, key=len, reverse=True)) + r")\b", rep, text, flags=re.I)


def counterfactual(predictor: Predictor, texts: list[str], kind: str) -> dict:
    if kind == "gender":
        pattern = re.compile(r"\b(" + "|".join(set(GENDER_SWAPS) | set(GENDER_SWAPS.values())) + r")\b", re.I)
        subset = [t for t in texts if pattern.search(t)][:500]
        variants = [[_swap_gender(t)] for t in subset]
    else:
        subset = [t for t in texts if _REGION_RE.search(t)][:300]
        variants = [[_REGION_RE.sub(r, t) for r in REGION_TERMS if r not in t][:3] for t in subset]
    if not subset:
        return {"n": 0, "flip_rate": 0.0, "mean_abs_conf_change": 0.0}
    base = predictor.model.predict_proba(subset)
    flips, deltas = [], []
    for b, vs in zip(base, variants):
        if not vs:
            continue
        pv = predictor.model.predict_proba(vs)
        flips.extend((pv.argmax(1) != b.argmax()).tolist())
        deltas.extend(np.abs(pv.max(1) - b.max()).tolist())
    return {"n": len(subset), "flip_rate": float(np.mean(flips)) if flips else 0.0,
            "mean_abs_conf_change": float(np.mean(deltas)) if deltas else 0.0}


def analyze(predictor: Predictor, test: pd.DataFrame) -> dict:
    preds = predictor.predict(test["text"].tolist())
    test = test.assign(pred=[p["predicted_class"] for p in preds],
                       unknown=[p["is_out_of_domain"] for p in preds])
    y, yhat = test["label"], test["pred"]
    labels = predictor.classes
    p, r, f, s = precision_recall_fscore_support(y, yhat, labels=labels, zero_division=0)
    by_topic = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i]),
                    "unknown_rate": float(test.loc[y == c, "unknown"].mean())} for i, c in enumerate(labels)}
    overall_acc = float((y == yhat).mean())
    by_source = {}
    for src, g in test.groupby("source"):
        if len(g) < 30:
            continue
        acc = float((g["label"] == g["pred"]).mean())
        by_source[src] = {"n": int(len(g)), "accuracy": acc,
                          "macro_f1": float(f1_score(g["label"], g["pred"], average="macro")),
                          "unknown_rate": float(g["unknown"].mean()), "gap_vs_overall": acc - overall_acc,
                          "label_mix": g["label"].value_counts(normalize=True).round(3).to_dict()}
    recalls = [v["recall"] for v in by_topic.values()]
    return {
        "model": predictor.metadata.get("model_name"), "version": predictor.metadata.get("version"),
        "overall_accuracy": overall_acc,
        "by_topic": by_topic, "topic_recall_gap": float(max(recalls) - min(recalls)),
        "by_source": by_source,
        "flagged_sources": [s for s, v in by_source.items() if abs(v["gap_vs_overall"]) > GAP_WARN],
        "counterfactual_gender": counterfactual(predictor, test["text"].tolist(), "gender"),
        "counterfactual_region": counterfactual(predictor, test["text"].tolist(), "region"),
    }


def to_markdown(res: dict) -> str:
    L = [f"# Fairness report: {res['model']} (v{res['version']})", "",
         f"Accuracy tổng: **{res['overall_accuracy']:.4f}**", "", "## 1. Theo chủ đề", "",
         "| Lớp | Precision | Recall | F1 | Support | Tỉ lệ unknown |", "|---|---|---|---|---|---|"]
    for c, v in res["by_topic"].items():
        L.append(f"| {c} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['support']} | "
                 f"{v['unknown_rate']:.3f} |")
    L += ["", f"Chênh lệch recall lớn nhất giữa các lớp: **{res['topic_recall_gap']:.4f}**", "",
          "## 2. Theo nguồn tin", "", "| Nguồn | n | Accuracy | Macro-F1 | Tỉ lệ unknown | Lệch so với tổng |",
          "|---|---|---|---|---|---|"]
    for s, v in res["by_source"].items():
        flag = " ⚠" if s in res["flagged_sources"] else ""
        L.append(f"| {s}{flag} | {v['n']} | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | {v['unknown_rate']:.3f} | "
                 f"{v['gap_vs_overall']:+.4f} |")
    L += ["", f"Nguồn lệch quá {GAP_WARN:.0%}: {', '.join(res['flagged_sources']) or 'không có'}. "
          "Lưu ý: tỉ lệ chủ đề của mỗi nguồn khác nhau (vd. AFP chủ yếu là World), nên một phần chênh lệch "
          "đến từ độ khó của chủ đề chứ không hẳn do nguồn.", "", "## 3. Counterfactual", "",
          "| Thay đổi | Số văn bản | Tỉ lệ đổi nhãn | Thay đổi độ tự tin TB |", "|---|---|---|---|"]
    for k in ("gender", "region"):
        v = res[f"counterfactual_{k}"]
        L.append(f"| {k} | {v['n']} | {v['flip_rate']:.4f} | {v['mean_abs_conf_change']:.4f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    predictor = Predictor.load()
    test = pd.read_csv(config.PROCESSED_DIR / "test.csv", keep_default_na=False)
    res = analyze(predictor, test)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "fairness.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    (config.REPORTS_DIR / "fairness.md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
