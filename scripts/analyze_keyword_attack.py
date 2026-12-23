"""Đo model bị lật nhãn thế nào khi người dùng gõ thêm từ khoá chủ đề, và vẽ bản đồ câu của model.

    python scripts/analyze_keyword_attack.py --model roberta            # chạy model, ghi JSON rồi vẽ hình
    python scripts/analyze_keyword_attack.py --plot-only                # vẽ lại hình từ JSON đã có

1. **Chèn từ khoá:** lấy mẫu phân tầng từ tập test, nối 1, 2 hoặc 5 lần từ khoá của từng chủ đề khác
   ("Tech", "Sports", "Business", "World") vào cuối bài rồi dự đoán lại, qua đúng ngưỡng ngoài miền đang phục vụ.
2. **Quy tắc hai nhãn sát nhau:** nếu chuyển người duyệt khi chênh lệch xác suất hai nhãn đầu < delta thì bắt được
   bao nhiêu bài bị lật sai, bao nhiêu bài sai sẵn có, và phải gửi thêm bao nhiêu bài bình thường cho người duyệt.
3. **Bản đồ câu:** vector token đầu (768 chiều) của tập test chiếu t-SNE xuống 2D, kèm câu ví dụ trước và sau khi
   chèn từ. Toạ độ 2D chỉ để nhìn; mức gần nhau được đo bằng 50 bài test gần nhất (cosine) trong không gian gốc.

Không train và không sửa model. Đầu ra: `reports/keyword_attack.json`, `reports/sentence_map.json`,
`reports/figures/sentence_map.png`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from docclass import config

KEYWORDS = {"World": "World", "Sports": "Sports", "Business": "Business", "Sci/Tech": "Tech"}
REPEATS = (1, 2, 5)
DELTAS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
APPLE = "Apple shares jumped 6% after the company reported record iPhone sales in the holiday quarter."
EXAMPLES = {"Câu gốc": APPLE, "Thêm “Tech”": f"{APPLE} Tech", "Thêm “Tech Tech”": f"{APPLE} Tech Tech"}


def margin(proba: np.ndarray) -> np.ndarray:
    top = np.sort(proba, axis=1)
    return top[:, -1] - top[:, -2]


def forward(pred, texts: list[str]) -> dict:
    """Xác suất, vector câu và quyết định ngoài miền, cùng cách tính với API."""
    from docclass.transformer import softmax_with_temperature

    logits, vecs = pred.model._forward(texts, vectors=True)
    proba = softmax_with_temperature(logits, pred.model.temperature)
    score = pred.model.ood_scorer.score(vecs) if pred.has_ood_scorer else None
    unknown = np.array([d[0] for d in pred.ood.decide(texts, proba, score)], dtype=bool)
    return {"proba": proba, "vecs": vecs, "unknown": unknown,
            "label": np.array(pred.classes)[proba.argmax(1)], "margin": margin(proba)}


def quantiles(x: np.ndarray) -> dict | None:
    return {f"p{q}": round(float(np.percentile(x, q)), 4) for q in (10, 25, 50, 75, 90)} if len(x) else None


def measure_attack(pred, texts: list[str], truth: np.ndarray, base: dict) -> dict:
    """Chỉ xét bài mà hệ thống đang xếp đúng và tự định tuyến (không unknown)."""
    good = (base["label"] == truth) & ~base["unknown"]
    result: dict = {"n_sample": len(texts), "n_correct_and_routed": int(good.sum()), "repeats": {}}
    for k in REPEATS:
        idx, target = [], []
        for t in config.LABELS:
            rows = np.where(good & (base["label"] != t))[0]
            idx += rows.tolist()
            target += [t] * len(rows)
        idx, target = np.array(idx), np.array(target)
        r = forward(pred, [texts[i] + (" " + KEYWORDS[t]) * k for i, t in zip(idx, target)])
        wrong = ~r["unknown"] & (r["label"] != truth[idx])
        any_wrong = np.zeros(len(texts), dtype=bool)
        any_wrong[idx[wrong]] = True
        result["repeats"][str(k)] = {
            "n_attacks": len(idx),
            "flipped_rate": float(wrong.mean()),
            "flipped_to_keyword_topic": float((wrong & (r["label"] == target)).mean()),
            "sent_to_human_rate": float(r["unknown"].mean()),
            "texts_flipped_by_any_keyword": float(any_wrong[good].mean()),
            "by_pair": {f"{a} + {KEYWORDS[t]}": {"n": int(m.sum()), "flipped_rate": float(wrong[m].mean())}
                        for a in config.LABELS for t in config.LABELS
                        if (m := (truth[idx] == a) & (target == t)).any()},
            "margin_after_attack_when_flipped": quantiles(r["margin"][wrong]),
            "margin_before_attack_when_flipped": quantiles(base["margin"][idx[wrong]]),
            "flips_caught_by_margin_rule": {str(d): float((r["margin"][wrong] < d).mean()) if wrong.any() else None
                                            for d in DELTAS},
        }
    return result


def margin_rule_cost(base: dict, truth: np.ndarray) -> dict:
    """Trên bài bình thường: phải gửi thêm bao nhiêu, bắt được bao nhiêu bài đang sai."""
    routed = ~base["unknown"]
    wrong = routed & (base["label"] != truth)
    out = {}
    for d in DELTAS:
        held = routed & (base["margin"] < d)
        kept = routed & ~held
        out[str(d)] = {"extra_sent_to_human": float(held.sum() / len(truth)),
                       "existing_errors_caught": float((held & wrong).sum() / max(1, wrong.sum())),
                       "accuracy_on_auto": float((base["label"] == truth)[kept].mean())}
    return {"n": len(truth), "accuracy_on_auto_now": float((base["label"] == truth)[routed].mean()), "by_delta": out}


def sentence_map(base: dict, truth: np.ndarray, ex: dict, n_points: int, classes: list[str]) -> dict:
    from docclass.projection import project_2d

    rng = np.random.default_rng(config.RANDOM_STATE)
    pick = np.sort(rng.choice(len(truth), min(n_points, len(truth)), replace=False))
    xy = project_2d(np.vstack([base["vecs"][pick], ex["vecs"]]))
    unit = base["vecs"] / np.linalg.norm(base["vecs"], axis=1, keepdims=True)
    q = ex["vecs"] / np.linalg.norm(ex["vecs"], axis=1, keepdims=True)
    examples = []
    for j, (name, text) in enumerate(EXAMPLES.items()):
        near = truth[np.argsort(-(unit @ q[j]))[:50]]
        examples.append({"name": name, "text": text, "xy": [round(float(v), 3) for v in xy[len(pick) + j]],
                         "label": "unknown" if ex["unknown"][j] else str(ex["label"][j]),
                         "proba": {c: round(float(p), 4) for c, p in zip(classes, ex["proba"][j])},
                         "nearest_50": {lab: int((near == lab).sum()) for lab in config.LABELS}})
    return {"n_points": len(pick), "labels": truth[pick].tolist(),
            "xy": [[round(float(a), 3), round(float(b), 3)] for a, b in xy[:len(pick)]], "examples": examples}


def plot(data: dict, out: Path) -> Path:
    from docclass.figures import _plt, _save
    from docclass.projection import AXIS_NOTE, TOPIC_COLORS

    plt = _plt()
    xy, labels = np.array(data["xy"]), np.array(data["labels"])
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    for lab in config.LABELS:
        m = labels == lab
        ax.scatter(xy[m, 0], xy[m, 1], s=8, alpha=0.55, color=TOPIC_COLORS[lab], linewidths=0, label=lab)
    first, last = data["examples"][0], data["examples"][-1]
    ax.annotate("", xy=last["xy"], xytext=first["xy"],
                arrowprops={"arrowstyle": "->", "color": "#191919", "lw": 1.6, "shrinkA": 7, "shrinkB": 7})
    for e, mark, dxy in ((first, "o", (-75, 50)), (last, "D", (14, -108))):  # nhãn đặt ở vùng trống, không đè lên điểm
        ax.scatter(*e["xy"], s=90, marker=mark, color="white", edgecolors="#191919", linewidths=2, zorder=5)
        ax.annotate(f"{e['name']} → {e['label']}", e["xy"], xytext=dxy, textcoords="offset points", ha="center",
                    fontsize=10, fontweight="bold", zorder=4,
                    arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 1, "shrinkB": 6},
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.92})
    ax.set_title(f"RoBERTa xếp {len(labels):,} bài test theo 4 chủ đề".replace(",", "."))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel(AXIS_NOTE, fontsize=9)
    ax.legend(markerscale=3, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4)
    return _save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="roberta")
    ap.add_argument("--n", type=int, default=2000, help="Số bài test để chèn từ khoá")
    ap.add_argument("--map-points", type=int, default=1500)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    map_json = config.REPORTS_DIR / "sentence_map.json"

    if not a.plot_only:
        from docclass.data import load_dataset, stratified_sample
        from docclass.predictor import Predictor

        pred = Predictor.load(name=a.model)
        test = load_dataset()[2]
        full = forward(pred, test["text"].tolist())
        truth = test["label"].to_numpy()
        sample = stratified_sample(test.assign(_row=np.arange(len(test))), a.n)
        rows = sample["_row"].to_numpy()
        base = {k: v[rows] for k, v in full.items()}
        report = {"model": pred.name, "device": str(pred.model.device), "keywords": KEYWORDS,
                  "attack": measure_attack(pred, sample["text"].tolist(), truth[rows], base),
                  "margin_rule_on_clean_test": margin_rule_cost(full, truth)}
        data = sentence_map(full, truth, forward(pred, list(EXAMPLES.values())), a.map_points, pred.classes)
        report["examples"] = data["examples"]
        (config.REPORTS_DIR / "keyword_attack.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        map_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    print(plot(json.loads(map_json.read_text(encoding="utf-8")), config.REPORTS_DIR / "figures" / "sentence_map.png"))


if __name__ == "__main__":
    main()
