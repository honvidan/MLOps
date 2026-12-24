"""Vẽ biểu đồ đánh giá vào `reports/figures/` (PNG, dùng cho README, docs và slide).

    python -m docclass.figures

- `experiments_config.png`, `learning_curve.png`: từ `reports/experiments.json`
  (sinh bởi `python -m docclass.experiments`) và `reports/reported_runs.json`.
- `model_comparison.png`: từ `reports/reported_runs.json` (số liệu các lần chạy đã báo cáo).
- `confusion_matrix_<model>.png`, `reliability.png`, `coverage.png`, `ood.png`: dự đoán lại tập test
  (và bộ OOD độc lập `ood_samples.txt`) bằng các model đang có trong `models/` (baseline, distilbert, roberta).
  Muốn có đủ ba đường thì đặt model đã train vào `models/distilbert/` và `models/roberta/` trước khi chạy.
- `reports/figures_summary.json`: số liệu đứng sau các biểu đồ trên (đọc lại được mà không cần model).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from docclass import config

log = logging.getLogger(__name__)

# Bảng màu: xanh dương cho baseline, cam cho DistilBERT, xanh lá cho RoBERTa (cố định theo model, không theo thứ hạng).
COLORS = {"baseline": "#257de0", "distilbert": "#f47230", "distilbert_cpu_8k": "#f47230", "roberta": "#1d9e75"}
LABELS = {"baseline": "TF-IDF + LogReg", "distilbert": "DistilBERT", "roberta": "RoBERTa"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 160,
        "savefig.bbox": "tight", "legend.frameon": False,
    })
    return plt


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    _plt().close(fig)
    log.info("-> %s", out)
    return out


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def plot_experiments(rows: list[dict], out_dir: Path, current: str = "1-2gram 300k C=8") -> Path:
    """Dot plot val macro-F1 theo cấu hình (trục zoom vì các cấu hình chênh nhau rất ít)."""
    plt = _plt()
    sweep = [r for r in rows if r["group"] == "config"]
    best = max(sweep, key=lambda r: r["val_macro_f1"])
    names = [r["name"] for r in sweep][::-1]
    vals = [r["val_macro_f1"] for r in sweep][::-1]
    tests = [r["test_macro_f1"] for r in sweep][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(names))
    ax.hlines(y, min(vals + tests) - 0.002, vals, color=GRID, linewidth=2)
    ax.scatter(vals, y, s=70, color=COLORS["baseline"], zorder=3, edgecolor="white", linewidth=2, label="val")
    ax.scatter(tests, y, s=70, color="white", edgecolor=COLORS["baseline"], linewidth=2, zorder=3, label="test")
    for yi, v, n in zip(y, vals, names):
        note = "  ← cao nhất theo val" if n == best["name"] else ("  ← đang dùng" if n == current else "")
        ax.text(v + 0.0006, yi, f"{v:.4f}" + note,
                va="center", fontsize=9.5, color=TEXT, fontweight="bold" if note else "normal")
    ax.set_yticks(y, names)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro-F1 (trục bắt đầu gần giá trị nhỏ nhất để thấy chênh lệch)")
    ax.set_title(f"Chọn cấu hình TF-IDF + LogReg: {len(sweep)} run, train {sweep[0]['train_rows']:,} bài")
    ax.legend(loc="lower right", ncols=2, labelcolor=TEXT_2)
    lo, hi = min(vals + tests), max(vals + tests)
    ax.set_xlim(lo - 0.003, hi + 0.008)
    return _save(fig, out_dir / "experiments_config.png")


def plot_learning_curve(rows: list[dict], reported: list[dict], out_dir: Path) -> Path:
    plt = _plt()
    lc = sorted((r for r in rows if r["group"] == "learning_curve"), key=lambda r: r["train_rows"])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = [r["train_rows"] for r in lc]
    yv = [r["test_macro_f1"] for r in lc]
    ax.plot(x, yv, color=COLORS["baseline"], linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, label=LABELS["baseline"])
    ax.annotate(f"{LABELS['baseline']}  {yv[-1]:.3f}", (x[-1], yv[-1]), xytext=(8, -14),
                textcoords="offset points", color=TEXT, fontsize=10)
    d = []
    for m, dy in (("distilbert", -7), ("roberta", 9)):  # lệch nhãn để hai điểm ở 108k không đè chữ lên nhau
        runs = [r for r in reported if r["key"].startswith(m)]
        if not runs:
            continue
        d += runs
        # Các lần chạy khác số epoch và phần cứng nên chỉ chấm điểm, không nối đường.
        ax.scatter([r["train_rows"] for r in runs], [r["test_macro_f1"] for r in runs], s=80, marker="s",
                   color=COLORS[m], edgecolor="white", linewidth=2, zorder=3, label=LABELS[m])
        for r in runs:
            full = r["train_rows"] == max(x)  # đủ dữ liệu: chữ một dòng; tập nhỏ: xuống dòng để không đè lên đường
            ax.annotate(f"{LABELS[m]} {r['test_macro_f1']:.3f}{' ' if full else chr(10)}"
                        f"({r.get('short', r['device'])})", (r["train_rows"], r["test_macro_f1"]),
                        xytext=(10, dy if full else -1), textcoords="offset points",
                        color=TEXT, fontsize=9.5, va="center")
    allx = sorted(set(x) | {r["train_rows"] for r in d})
    ax.set_xscale("log")
    ax.set_xticks(allx, [f"{v / 1000:.0f}k" for v in allx])
    ax.minorticks_off()
    ax.set_xlabel("Số bài train (thang log)")
    ax.set_ylabel("Test macro-F1 (7.600 bài)")
    ax.set_title("Learning curve: test macro-F1 theo số bài train")
    ax.legend(loc="lower right", labelcolor=TEXT_2)
    ax.set_xlim(allx[0] * 0.8, allx[-1] * 5)
    return _save(fig, out_dir / "learning_curve.png")


def plot_model_comparison(reported: list[dict], out_dir: Path) -> Path:
    """3 ô nhỏ, mỗi ô một chỉ số (thang khác nhau nên không gộp trục)."""
    plt = _plt()
    runs = [r for r in reported if r["key"] in ("baseline", "distilbert", "roberta")]
    panels = [("test_macro_f1", "Test macro-F1", "cao hơn tốt hơn", "{:.3f}"),
              ("test_ece", "ECE (sai lệch độ tin cậy)", "thấp hơn tốt hơn", "{:.3f}"),
              ("ood_auroc", "OOD AUROC", "cao hơn tốt hơn", "{:.3f}")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (k, title, hint, fmt) in zip(axes, panels):
        vals = [r[k] for r in runs]
        bars = ax.bar([LABELS[r["key"]] for r in runs], vals, width=0.6,
                      color=[COLORS[r["key"]] for r in runs], edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom",
                    fontsize=10.5, color=TEXT, fontweight="bold")
        ax.set_title(f"{title}\n", fontsize=11.5)
        ax.text(0.5, 1.02, hint, transform=ax.transAxes, ha="center", fontsize=9, color=TEXT_2)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=9.5)
    fig.suptitle("Ba model trên cùng dữ liệu (train 107.640 bài, test 7.600 bài)",
                 fontweight="bold", color=TEXT, y=1.04)
    fig.tight_layout()
    return _save(fig, out_dir / "model_comparison.png")


def plot_confusion(name: str, y_true, proba, classes, out_dir: Path) -> Path:
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.metrics import confusion_matrix

    plt = _plt()
    classes = list(classes)
    order = sorted(classes)
    pred = np.asarray(classes)[np.asarray(proba).argmax(1)]
    cm = confusion_matrix(y_true, pred, labels=order).astype(float)
    pct = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(pct, cmap=LinearSegmentedColormap.from_list("blue", BLUE_RAMP), vmin=0, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{pct[i, j]:.1%}\n{int(cm[i, j]):,}", ha="center", va="center", fontsize=9.5,
                    color="white" if pct[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(len(order)), order)
    ax.grid(False)
    ax.set_xlabel("Model dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(f"Confusion matrix: {LABELS.get(name, name)} (test, % theo hàng)", fontsize=12)
    for s in ax.spines.values():
        s.set_visible(False)
    return _save(fig, out_dir / f"confusion_matrix_{name}.png")


def plot_reliability(preds: dict, out_dir: Path, n_bins: int = 10) -> Path:
    from docclass.evaluate import expected_calibration_error

    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(0.76, 0.55, "hiệu chỉnh hoàn hảo", rotation=38, color=TEXT_2, fontsize=9)
    bins = np.linspace(0, 1, n_bins + 1)
    for name, (y, proba, classes) in preds.items():
        conf = proba.max(1)
        correct = np.asarray(classes)[proba.argmax(1)] == np.asarray(y)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 20:
                xs.append(conf[m].mean())
                ys.append(correct[m].mean())
        ece = expected_calibration_error(y, proba, classes)
        ax.plot(xs, ys, color=COLORS[name], linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=2, label=f"{LABELS[name]} (ECE {ece:.3f})")
    ax.set_xlim(0.2, 1.01)
    ax.set_ylim(0.2, 1.01)
    ax.set_xlabel("Độ tin cậy model báo (trung bình mỗi nhóm)")
    ax.set_ylabel("Tỉ lệ đoán đúng thực tế")
    ax.set_title("Reliability diagram (test)", fontsize=12)
    ax.legend(loc="upper left", labelcolor=TEXT)
    return _save(fig, out_dir / "reliability.png")


def plot_coverage(preds: dict, thresholds: dict, out_dir: Path) -> Path:
    """Độ chính xác trên phần tin được tự định tuyến khi hạ dần tỉ lệ tự động (coverage)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for name, (y, proba, classes) in preds.items():
        conf = proba.max(1)
        correct = (np.asarray(classes)[proba.argmax(1)] == np.asarray(y))[np.argsort(-conf)]
        n = np.arange(1, len(correct) + 1)
        cov, acc = n / len(correct), np.cumsum(correct) / n
        ax.plot(cov, acc, color=COLORS[name], linewidth=2, label=LABELS[name])
        thr = thresholds.get(name)
        if thr is not None:
            c = float((conf >= thr).mean())
            a = float(acc[max(int(round(c * len(acc))) - 1, 0)])
            ax.scatter([c], [a], s=70, color=COLORS[name], edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"ngưỡng OOD: tự động {c:.0%}, đúng {a:.1%}", (c, a), xytext=(-190, -26),
                        textcoords="offset points", fontsize=9, color=TEXT,
                        arrowprops={"arrowstyle": "-", "color": TEXT_2, "linewidth": 0.8})
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Tỉ lệ tin tự định tuyến (coverage)")
    ax.set_ylabel("Độ chính xác trên phần tự định tuyến")
    ax.set_title("Coverage curve: đổi tỉ lệ tự động lấy độ chính xác (test)", fontsize=12)
    ax.legend(loc="lower left", labelcolor=TEXT)
    return _save(fig, out_dir / "coverage.png")


def load_ood_groups() -> list[tuple[str, str]]:
    """(nhóm, văn bản) của bộ OOD độc lập, nhóm lấy từ các tiêu đề `# N. tên` trong `ood_samples.txt`."""
    import re
    from importlib import resources

    raw = resources.files("docclass.resources").joinpath("ood_samples.txt").read_text(encoding="utf-8")
    group, out = "khác", []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.match(r"#\s*(\d+)\.\s*(.+)", s)
            if m:
                group = f"{m.group(1)}. {m.group(2)}"
            continue
        out.append((group, s))
    return out


def ood_scores(model, threshold: float, in_texts: list[str], ood: list[tuple[str, str]]) -> dict:
    """Điểm trong miền như `evaluate_ood` (cùng AUROC/FPR@95), kèm văn bản OOD nào bị gắn `unknown` ở ngưỡng phục vụ."""
    from docclass.models import unigram_vocab
    from docclass.ood import OODDetector, in_domain_score, predict_with_score

    det = OODDetector(threshold=threshold, vocabulary=unigram_vocab(model))
    ood_texts = [t for _, t in ood]
    p_in, raw_in = predict_with_score(model, in_texts)
    p_out, raw_out = predict_with_score(model, ood_texts)
    return {
        "s_in": in_domain_score(in_texts, p_in, det.vocabulary, det.max_oov_ratio, raw_in),
        "s_out": in_domain_score(ood_texts, p_out, det.vocabulary, det.max_oov_ratio, raw_out),
        "flag_out": np.array([d[0] for d in det.decide(ood_texts, p_out, raw_out)]),
        "groups": [g for g, _ in ood],
    }


def plot_ood(results: dict, out_dir: Path) -> Path:
    """Trái: ROC phát hiện văn bản ngoài miền. Phải: tỉ lệ bị gắn `unknown` theo từng nhóm ở ngưỡng phục vụ."""
    import textwrap

    from matplotlib.ticker import PercentFormatter
    from sklearn.metrics import roc_auc_score, roc_curve

    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle="--")
    ax.axvline(0.05, color=GRID, linewidth=1.5, zorder=0)
    groups = list(dict.fromkeys(g for r in results.values() for g in r["groups"]))
    width = 0.8 / max(len(results), 1)
    for k, (name, r) in enumerate(results.items()):
        y = np.r_[np.zeros(len(r["s_in"])), np.ones(len(r["s_out"]))]
        score = -np.r_[r["s_in"], r["s_out"]]
        fpr, tpr, _ = roc_curve(y, score)
        auroc = roc_auc_score(y, score)
        thr_95 = np.quantile(r["s_in"], 0.05)
        caught = float((r["s_out"] < thr_95).mean())
        ax.plot(fpr, tpr, color=COLORS[name], linewidth=2,
                label=f"{LABELS[name]}: AUROC {auroc:.3f}, bắt {caught:.0%}")
        ax.scatter([0.05], [caught], s=70, color=COLORS[name], edgecolor="white", linewidth=2, zorder=3)
        g = np.asarray(r["groups"])
        rates = [float(r["flag_out"][g == grp].mean()) for grp in groups]
        pos = np.arange(len(groups)) + (k - (len(results) - 1) / 2) * width
        bx.barh(pos, rates, height=width, color=COLORS[name], edgecolor="white", linewidth=1,
                label=LABELS[name])
    ax.set_xlabel("Tỉ lệ tin trong miền bị từ chối nhầm")
    ax.set_ylabel("Tỉ lệ văn bản ngoài miền bị bắt")
    ax.set_title("ROC phát hiện văn bản ngoài miền", fontsize=12)
    ax.text(0.065, 0.3, "giữ 95% tin\ntrong miền", color=TEXT_2, fontsize=9)
    ax.legend(loc="lower right", labelcolor=TEXT, fontsize=9, title="bắt = % ngoài miền bị bắt khi giữ 95% tin",
              title_fontsize=8.5)
    bx.set_yticks(range(len(groups)), [textwrap.fill(g, 34) for g in groups], fontsize=9)
    bx.invert_yaxis()
    bx.set_xlim(0, 1)
    bx.xaxis.set_major_formatter(PercentFormatter(1.0))
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("Tỉ lệ bị gắn `unknown` ở ngưỡng đang phục vụ")
    bx.set_title("Theo nhóm văn bản ngoài miền (ood_samples.txt)", fontsize=12)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(results), labelcolor=TEXT)
    fig.tight_layout()
    return _save(fig, out_dir / "ood.png")


def write_summary(preds: dict, thresholds: dict, ood_res: dict, out_dir: Path) -> Path:
    """Số liệu đứng sau các biểu đồ dự đoán lại (`reports/figures_summary.json`), để docs và notebook đọc lại
    mà không cần model: ma trận nhầm lẫn, coverage và phát hiện văn bản ngoài miền theo nhóm."""
    summary: dict = {"confusion": {}, "coverage": {}, "ood": {}}
    for name, (y, proba, classes) in preds.items():
        order = sorted(map(str, classes))
        pred = np.asarray(classes)[proba.argmax(1)]
        y = np.asarray(y)
        summary["confusion"][name] = {
            "labels": order,
            "row_pct": [[float(((y == a) & (pred == b)).sum() / max((y == a).sum(), 1)) for b in order]
                        for a in order],
        }
        conf = proba.max(1)
        correct = (pred == y)[np.argsort(-conf)]
        acc = np.cumsum(correct) / np.arange(1, len(correct) + 1)
        thr = thresholds.get(name)
        cov_thr = float((conf >= thr).mean()) if thr is not None else None
        summary["coverage"][name] = {
            "ood_threshold": thr,
            "coverage_at_threshold": cov_thr,
            "accuracy_at_threshold": float(acc[max(int(round(cov_thr * len(acc))) - 1, 0)]) if thr else None,
            "max_coverage_for_accuracy": {f"{t:.2f}": float((np.nonzero(acc >= t)[0].max() + 1) / len(acc))
                                          if (acc >= t).any() else 0.0 for t in (0.95, 0.97, 0.98)},
        }
    for name, r in ood_res.items():
        thr_95 = float(np.quantile(r["s_in"], 0.05))
        g = np.asarray(r["groups"])
        summary["ood"][name] = {
            "n_in_domain": int(len(r["s_in"])),
            "n_ood": int(len(r["s_out"])),
            "caught_at_95_in_domain": float((r["s_out"] < thr_95).mean()),
            "flagged_unknown_at_serving_threshold": float(r["flag_out"].mean()),
            "groups": {grp: {"n": int((g == grp).sum()), "flagged_unknown": float(r["flag_out"][g == grp].mean())}
                       for grp in dict.fromkeys(r["groups"])},
        }
    path = out_dir / "figures_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=config.REPORTS_DIR / "figures")
    ap.add_argument("--skip-models", action="store_true", help="Chỉ vẽ biểu đồ từ file JSON, không dự đoán lại")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out: list[Path] = []
    rep = (_load_json(config.REPORTS_DIR / "reported_runs.json") or {}).get("runs", [])
    rows = _load_json(config.REPORTS_DIR / "experiments.json")
    if rows:
        out += [plot_experiments(rows, args.out), plot_learning_curve(rows, rep, args.out)]
    if rep:
        out.append(plot_model_comparison(rep, args.out))
    if not args.skip_models:
        from docclass.data import load_dataset
        from docclass.model_io import is_trained, load_model

        _, _, test = load_dataset()
        in_texts = test["text"].sample(min(1000, len(test)), random_state=0).tolist()  # như evaluate_model
        ood = load_ood_groups()
        preds, thresholds, ood_res = {}, {}, {}
        for name in config.MODEL_NAMES:
            if not is_trained(name):
                log.info("Bỏ qua %s: chưa có model trong %s", name, config.MODELS_DIR)
                continue
            model, meta = load_model(name)
            proba = np.asarray(model.predict_proba(test["text"].tolist()))
            preds[name] = (test["label"].to_numpy(), proba, model.classes_)
            # Ngưỡng Mahalanobis không cùng thang với xác suất cực đại nên không vẽ lên đường coverage
            thresholds[name] = None if getattr(model, "ood_scorer", None) is not None else meta.get("ood_threshold")
            out.append(plot_confusion(name, test["label"], proba, model.classes_, args.out))
            ood_res[name] = ood_scores(model, float(meta.get("ood_threshold") or config.DEFAULT_OOD_THRESHOLD),
                                       in_texts, ood)
        if preds:
            out += [plot_reliability(preds, args.out), plot_coverage(preds, thresholds, args.out),
                    plot_ood(ood_res, args.out),
                    write_summary(preds, thresholds, ood_res, config.REPORTS_DIR)]
    return out


if __name__ == "__main__":
    main()
