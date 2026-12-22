"""Chiếu dữ liệu xuống 2 chiều để so sánh cách TF-IDF và DistilBERT tách 4 chủ đề (hình cho slide phần dữ liệu).

    python -m docclass.projection                       # hoặc: make projection
    python -m docclass.projection --n 1500 --distilbert models/distilbert

- **TF-IDF:** dùng TF-IDF của baseline trong `models/baseline` (chưa có thì fit TF-IDF mới trên tập train),
  giảm còn 50 chiều bằng TruncatedSVD rồi chiếu t-SNE.
- **DistilBERT:** vector `[CLS]` 768 chiều từ checkpoint `models/distilbert` (hoặc `--distilbert PATH`),
  rồi chiếu t-SNE. Không có checkpoint thì bỏ qua hình này và ghi lý do vào log và summary.

Toạ độ trên trục chỉ là kết quả phép xoay và chiếu, không mang ý nghĩa để giải thích, nên hình ẩn số trên trục.
Điều cần xem là các chủ đề tách nhau rõ hay chồng lên nhau. Điểm silhouette (cosine, từ -1 đến 1, càng cao càng
tách rõ) đo trên không gian gốc, không phải trên hình 2D.

Đầu ra trong `reports/figures/`: `projection_tfidf.png`, `projection_distilbert.png` (nếu có checkpoint),
`projection_2d.png` (hai hình đặt cạnh nhau, khi có cả DistilBERT) và `reports/projection_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from docclass import config

log = logging.getLogger(__name__)

TOPIC_COLORS = dict(zip(config.LABELS, ["#2370cd", "#1d9e75", "#ef9f27", "#d4537e"]))
AXIS_NOTE = "Toạ độ chỉ là kết quả phép chiếu t-SNE, không mang ý nghĩa"


# ---------------------------------------------------------------- không gian đặc trưng
def tfidf_space(texts: list[str], models_dir: Path | None = None, fit_texts: list[str] | None = None,
                n_components: int = 50, seed: int = config.RANDOM_STATE) -> tuple[np.ndarray, str]:
    """TF-IDF -> TruncatedSVD. Ưu tiên TF-IDF đã fit trong baseline để hình khớp với model đang dùng."""
    from sklearn.decomposition import TruncatedSVD

    from docclass.model_io import is_trained, load_model
    from docclass.models import build_vectorizer, get_vectorizer

    vec, source = None, ""
    if is_trained("baseline", models_dir):
        model, _ = load_model("baseline", models_dir)
        vec = get_vectorizer(model)
        source = "TF-IDF của baseline"
    if vec is None:
        vec = build_vectorizer(min_df=1).fit(fit_texts or texts)
        source = "TF-IDF fit mới (chưa có models/baseline)"
    X = vec.transform(texts)
    k = max(2, min(n_components, X.shape[1] - 1, X.shape[0] - 1))
    return TruncatedSVD(k, random_state=seed).fit_transform(X), f"{source}, SVD {k} chiều"


def distilbert_space(texts: list[str], checkpoint: Path, batch_size: int = 64) -> np.ndarray:
    """Vector `[CLS]` ở lớp cuối của encoder (trước lớp phân loại)."""
    import torch

    from docclass.transformer import TransformerClassifier, _encode_batch

    clf = TransformerClassifier.load(Path(checkpoint))
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            b = _encode_batch(clf.tokenizer, texts[i:i + batch_size], clf.max_length, clf.truncation_strategy)
            b = {k: v.to(clf.device) for k, v in b.items()}
            out.append(clf.model.base_model(**b).last_hidden_state[:, 0].float().cpu().numpy())
    return np.vstack(out)


def project_2d(X: np.ndarray, seed: int = config.RANDOM_STATE) -> np.ndarray:
    from sklearn.manifold import TSNE

    perplexity = float(min(30, max(2, (len(X) - 1) // 3)))
    return TSNE(2, random_state=seed, init="pca", perplexity=perplexity).fit_transform(np.asarray(X))


def silhouette(X: np.ndarray, labels) -> float | None:
    from sklearn.metrics import silhouette_score

    labels = np.asarray(labels)
    if len(set(labels)) < 2 or len(labels) <= len(set(labels)):
        return None
    return float(silhouette_score(X, labels, metric="cosine"))


# ---------------------------------------------------------------- vẽ
def _panel(ax, xy: np.ndarray, labels, title: str, sil: float | None) -> None:
    labels = np.asarray(labels)
    for lab in config.LABELS:
        m = labels == lab
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], s=7, alpha=0.7, label=lab, color=TOPIC_COLORS[lab], linewidths=0)
    ax.set_title(title + (f"\nsilhouette = {sil:.3f}" if sil is not None else ""))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel(AXIS_NOTE, fontsize=9)


def plot_projections(panels: dict[str, dict], out_dir: Path) -> list[Path]:
    """`panels`: {key: {"title", "xy", "labels", "silhouette"}} -> 1 hình mỗi key + 1 hình gộp (khi có từ 2 hình)."""
    from docclass.figures import _plt, _save

    plt = _plt()
    paths = []
    for key, p in panels.items():
        fig, ax = plt.subplots(figsize=(7, 6))
        _panel(ax, p["xy"], p["labels"], p["title"], p["silhouette"])
        ax.legend(markerscale=3, loc="best")
        paths.append(_save(fig, out_dir / f"projection_{key}.png"))
    if len(panels) < 2:  # chỉ có TF-IDF thì không cần hình gộp
        return paths
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 6), squeeze=False)
    for ax, p in zip(axes[0], panels.values()):
        _panel(ax, p["xy"], p["labels"], p["title"], p["silhouette"])
    axes[0][0].legend(markerscale=3, loc="best")
    paths.append(_save(fig, out_dir / "projection_2d.png"))
    return paths


# ---------------------------------------------------------------- chạy
def run(texts: list[str], labels: list[str], out_dir: Path | None = None, models_dir: Path | None = None,
        distilbert: Path | None = None, fit_texts: list[str] | None = None,
        seed: int = config.RANDOM_STATE) -> dict:
    out_dir = Path(out_dir or config.REPORTS_DIR / "figures")
    models_dir = Path(models_dir or config.MODELS_DIR)
    labels = list(labels)
    summary: dict = {"n_points": len(texts), "method": "t-SNE (perplexity <= 30, init=pca)",
                     "axis_note": AXIS_NOTE, "panels": {}}
    panels: dict[str, dict] = {}

    X, source = tfidf_space(texts, models_dir, fit_texts=fit_texts, seed=seed)
    sil = silhouette(X, labels)
    panels["tfidf"] = {"title": source, "xy": project_2d(X, seed), "labels": labels,
                       "silhouette": sil}
    summary["panels"]["tfidf"] = {"source": source, "silhouette_cosine": sil}

    ckpt = Path(distilbert) if distilbert else models_dir / "distilbert"
    if (ckpt / "labels.json").exists():
        X = distilbert_space(texts, ckpt)
        sil = silhouette(X, labels)
        panels["distilbert"] = {"title": "DistilBERT ([CLS] 768 chiều, đã fine-tune)", "xy": project_2d(X, seed),
                                "labels": labels, "silhouette": sil}
        summary["panels"]["distilbert"] = {"source": str(ckpt), "silhouette_cosine": sil}
    else:
        try:
            shown = ckpt.resolve().relative_to(config.ROOT)
        except ValueError:
            shown = ckpt
        reason = (f"Không có checkpoint DistilBERT ở {shown}: bỏ qua hình DistilBERT. Giải nén model vào "
                  "models/distilbert (hoặc truyền --distilbert PATH) rồi chạy lại.")
        log.warning(reason)
        summary["panels"]["distilbert"] = {"skipped": reason}

    summary["figures"] = [p.name for p in plot_projections(panels, out_dir)]
    (out_dir.parent / "projection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1500, help="Số bài test lấy mẫu phân tầng để chiếu (mặc định 1500)")
    ap.add_argument("--distilbert", type=Path, default=None, help="Checkpoint DistilBERT (mặc định models/distilbert)")
    ap.add_argument("--out", type=Path, default=None, help="Thư mục hình (mặc định reports/figures)")
    a = ap.parse_args(argv)

    from docclass.data import load_dataset, stratified_sample

    train, _, test = load_dataset()
    pts = stratified_sample(test, a.n)
    summary = run(pts["text"].tolist(), pts["label"].tolist(), out_dir=a.out, distilbert=a.distilbert,
                  fit_texts=stratified_sample(train, 20_000)["text"].tolist())
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
