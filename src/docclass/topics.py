"""Phân cụm kho bài và đặt tên cụm (HDBSCAN), rồi gắn tên cụm vào kết quả semantic search.

    python -m docclass.topics            # hoặc: make topics (cần chạy `make search-index` trước), khoảng 15 phút CPU
    python -m docclass.topics --n 12000  # tìm cụm trên mẫu 12.000 bài, dưới 1 phút

Các bước:
1. Lấy toàn bộ bài trong chỉ mục semantic search (hoặc mẫu phân tầng `--n` bài), dùng lại vector đã có.
2. t-SNE xuống 2 chiều rồi HDBSCAN. Số cụm do thuật toán tự tìm; bài không thuộc vùng dày nào là nhiễu.
3. Đặt tên cụm bằng từ khoá: từ có TF-IDF trung bình trong cụm cao hơn hẳn phần còn lại của mẫu.
4. Bài đã thuộc cụm HDBSCAN thì giữ nguyên. Bài còn lại (nhiễu, hoặc nằm ngoài mẫu) được gán về cụm có tâm gần nhất
   trong không gian vector gốc; bài nằm xa tâm hơn 90% thành viên của cụm thì không gán (-1).

Phân cụm **không dùng nhãn và không train lại model phân loại**; nhãn chỉ dùng để đo độ thuần của cụm. t-SNE bóp méo
khoảng cách và mật độ, nên số cụm và ranh giới cụm phụ thuộc tham số: dùng để khám phá và gợi ý, không phải nhãn chuẩn.

Đầu ra: `topics.json` + `topic_ids.npy` trong thư mục chỉ mục (`/search` và `/topics` đọc), `reports/topics.md`,
`reports/topics_summary.json` và `reports/figures/topics_hdbscan.png`.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from docclass import config

log = logging.getLogger(__name__)

NOISE = -1
MIN_SAMPLES = 10
MIXED_BELOW = 0.7  # nhãn chính chiếm ít hơn mức này thì cụm bị coi là lẫn nhãn
# Tên hãng tin và mảnh HTML còn sót: xuất hiện khắp nơi nên không giúp phân biệt cụm
NEWS_STOPWORDS = {"reuters", "ap", "afp", "said", "says", "new", "quot", "lt", "gt", "http", "www", "com", "href",
                  "fullquote", "year", "years", "ticker", "quote", "profile", "research"}


def cluster_2d(xy: np.ndarray, min_cluster_size: int = 50, min_samples: int = 10) -> np.ndarray:
    from sklearn.cluster import HDBSCAN

    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, copy=True).fit_predict(xy)


def cluster_keywords(texts: list[str], ids: np.ndarray, top: int = 8, min_df: int = 3) -> dict[int, list[str]]:
    """Từ khoá đặc trưng của từng cụm: TF-IDF trung bình trong cụm trừ trung bình ngoài cụm (kể cả bài nhiễu).

    Lấy hiệu thay vì chỉ lấy TF-IDF cao nhất trong cụm, vì từ chung như "game" cao ở mọi cụm thể thao."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

    vec = TfidfVectorizer(stop_words=sorted(ENGLISH_STOP_WORDS | NEWS_STOPWORDS), min_df=min_df,
                          token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    T = vec.fit_transform(texts)
    words, total = vec.get_feature_names_out(), np.asarray(T.sum(0)).ravel()
    out = {}
    for c in sorted(set(ids.tolist()) - {NOISE}):
        m = ids == c
        inside = np.asarray(T[m].sum(0)).ravel()
        diff = inside / m.sum() - (total - inside) / max(1, len(ids) - m.sum())
        out[c] = [str(words[i]) for i in diff.argsort()[::-1][:top] if diff[i] > 0]
    return out


def topic_name(keywords: list[str], n: int = 3) -> str:
    return " · ".join(keywords[:n]) or "(không rõ)"


def assign_all(vectors: np.ndarray, sample_rows: np.ndarray, ids: np.ndarray, keep: float = 0.9) -> np.ndarray:
    """Gán mọi vector (đã chuẩn hoá L2) về tâm cụm gần nhất; xa hơn `keep` phần thành viên của cụm thì là nhiễu."""
    n_topics = int(ids.max()) + 1
    out = np.full(len(vectors), NOISE, dtype=np.int16)
    if n_topics == 0:
        return out
    X = vectors[sample_rows]
    centers = np.stack([X[ids == c].mean(0) for c in range(n_topics)])
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
    floor = np.array([np.quantile(X[ids == c] @ centers[c], 1 - keep) for c in range(n_topics)])
    sims = vectors @ centers.T
    best = sims.argmax(1)
    ok = sims[np.arange(len(vectors)), best] >= floor[best] - 1e-6  # sai số float32 ở đúng ngưỡng
    out[ok] = best[ok]
    return out


def default_min_cluster_size(n: int) -> int:
    """Khoảng 0,3% số bài: giữ độ mịn của cụm gần như nhau khi đổi cỡ mẫu."""
    return max(5, round(n * 0.003))


def build_topics(index, n: int | None = None, min_cluster_size: int | None = None, min_samples: int = MIN_SAMPLES,
                 seed: int = config.RANDOM_STATE) -> tuple[dict, np.ndarray, pd.DataFrame]:
    """`n=None`: tìm cụm trên mọi bài.

    Trả về (thông tin các cụm, id cụm của mọi bài trong chỉ mục, bảng mẫu có toạ độ 2D để vẽ)."""
    from docclass.data import stratified_sample
    from docclass.projection import project_2d

    sample = stratified_sample(index.articles.assign(row=np.arange(len(index))), n, seed)
    rows = sample["row"].to_numpy()
    min_cluster_size = min_cluster_size or default_min_cluster_size(len(sample))
    xy = project_2d(index.vectors[rows], seed)
    ids = cluster_2d(xy, min_cluster_size, min_samples)
    keywords = cluster_keywords(sample["text"].tolist(), ids, min_df=min(3, max(1, len(sample) // 100)))
    all_ids = assign_all(index.vectors, rows, ids)
    clustered = ids != NOISE
    # Độ tin cậy của bước gán: với bài HDBSCAN đã xếp cụm, tâm gần nhất có trỏ về đúng cụm đó không
    agree = float((all_ids[rows[clustered]] == ids[clustered]).mean()) if clustered.any() else 0.0
    all_ids[rows[clustered]] = ids[clustered]

    topics = []
    for c, kw in keywords.items():
        members = sample["label"][ids == c]
        share = members.value_counts(normalize=True)
        topics.append({"id": int(c), "name": topic_name(kw), "keywords": kw, "label": str(share.index[0]),
                       "label_share": float(share.iloc[0]), "n_sample": int(len(members)),
                       "n_articles": int((all_ids == c).sum())})
    info = {"method": "t-SNE 2 chiều + HDBSCAN", "encoder": str(index.meta.get("encoder")),
            "index_built_at": index.meta.get("built_at"),
            "params": {"n_sample": len(sample), "min_cluster_size": min_cluster_size, "min_samples": min_samples,
                       "seed": seed},
            "n_topics": len(topics), "sample_noise_ratio": float((~clustered).mean()),
            "mean_label_share": float(np.mean([t["label_share"] for t in topics])) if topics else None,
            "assign_agreement": agree, "n_articles": len(index),
            "assigned_ratio": float((all_ids != NOISE).mean()), "topics": topics}
    return info, all_ids, sample.assign(x=xy[:, 0], y=xy[:, 1], topic=ids)


# ---------------------------------------------------------------- phân cấp: 4 nhãn -> cụm
def topic_tree(topics: list[dict]) -> list[dict]:
    """Hai tầng: 4 nhãn AG News là chủ đề lớn, cụm HDBSCAN là chủ đề con của nhãn chiếm nhiều bài nhất trong cụm."""
    groups = []
    for label in config.LABELS:
        children = sorted((t for t in topics if t["label"] == label), key=lambda t: -t["n_articles"])
        groups.append({"label": label, "n_topics": len(children), "n_articles": sum(t["n_articles"] for t in children),
                       "topics": [{**t, "mixed": t["label_share"] < MIXED_BELOW} for t in children]})
    return groups


def representatives(vectors: np.ndarray, ids: np.ndarray, topic_id: int, texts, k: int = 5) -> list[int]:
    """Vị trí `k` bài gần tâm cụm nhất, gần trước; bài trùng nội dung chỉ lấy một lần."""
    rows = np.flatnonzero(ids == topic_id)
    if not len(rows):
        return []
    X = vectors[rows]
    out, seen = [], set()
    for i in np.argsort(-(X @ X.mean(0)), kind="stable"):
        row = int(rows[i])
        if texts[row] in seen:
            continue
        seen.add(texts[row])
        out.append(row)
        if len(out) == k:
            break
    return out


# ---------------------------------------------------------------- lưu / nạp
def save_topics(info: dict, all_ids: np.ndarray, out_dir: Path) -> None:
    out = Path(out_dir)
    np.save(out / "topic_ids.npy", all_ids)
    (out / "topics.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def load_topics(index_dir: Path, meta: dict, n_articles: int) -> tuple[dict, np.ndarray] | None:
    """None nếu chưa phân cụm, hoặc chỉ mục đã được dựng lại sau lần phân cụm cuối (id cụm không còn khớp bài)."""
    d = Path(index_dir)
    if not (d / "topics.json").exists() or not (d / "topic_ids.npy").exists():
        return None
    info, ids = json.loads((d / "topics.json").read_text(encoding="utf-8")), np.load(d / "topic_ids.npy")
    if len(ids) != n_articles or info.get("index_built_at") != meta.get("built_at"):
        log.warning("Cụm chủ đề ở %s thuộc chỉ mục cũ, bỏ qua. Chạy lại `make topics`.", d)
        return None
    return info, ids


# ---------------------------------------------------------------- báo cáo
def plot_topics(sample: pd.DataFrame, info: dict, out: Path, n_names: int = 24) -> Path:
    from docclass.figures import _plt, _save
    from docclass.projection import AXIS_NOTE, TOPIC_COLORS

    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 9))
    noise = sample["topic"] == NOISE
    size = 5 if len(sample) < 20_000 else 1.2
    ax.scatter(sample["x"][noise], sample["y"][noise], s=size, color="#d5d9de", linewidths=0, label="Nhiễu")
    label_of = {t["id"]: t["label"] for t in info["topics"]}
    main_label = sample["topic"].map(label_of)
    for lab in config.LABELS:
        m = main_label == lab
        ax.scatter(sample["x"][m], sample["y"][m], s=size, alpha=0.6, color=TOPIC_COLORS[lab], linewidths=0,
                   label=f"Cụm chủ yếu {lab}")
    for t in sorted(info["topics"], key=lambda t: -t["n_sample"])[:n_names]:
        m = sample["topic"] == t["id"]
        ax.text(sample["x"][m].median(), sample["y"][m].median(), t["name"], fontsize=8, ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.75})
    ax.set_title(f"HDBSCAN tìm ra {info['n_topics']} cụm trên {len(sample):,} bài".replace(",", ".")
                 + f", {info['sample_noise_ratio']:.0%} là nhiễu")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel(AXIS_NOTE, fontsize=9)
    ax.legend(markerscale=20 / size, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=5)
    return _save(fig, out)


def to_markdown(info: dict) -> str:
    p, tree = info["params"], topic_tree(info["topics"])
    lines = ["# Cụm chủ đề (HDBSCAN)", "",
             (f"Sinh bởi `make topics`: {info['method']} trên {p['n_sample']} bài, encoder `{info['encoder']}`, "
              f"`min_cluster_size={p['min_cluster_size']}`, `min_samples={p['min_samples']}`."), "",
             f"- Số cụm: **{info['n_topics']}**. Bài nhiễu khi tìm cụm: **{info['sample_noise_ratio']:.1%}**.",
             (f"- Sau khi gán thêm bài gần tâm cụm: **{info['assigned_ratio']:.1%}** trong {info['n_articles']} bài "
              "của chỉ mục có tên cụm."),
             (f"- Kiểm tra bước gán: với bài HDBSCAN đã xếp cụm, tâm gần nhất trỏ về đúng cụm đó ở "
              f"**{info['assign_agreement']:.1%}** số bài."), "",
             "## Chủ đề lớn và chủ đề con", "",
             ("4 nhãn AG News là chủ đề lớn, mỗi cụm là chủ đề con của nhãn chiếm nhiều bài nhất trong cụm. "
              f"Cụm có nhãn chính dưới {MIXED_BELOW:.0%} được đánh dấu *lẫn nhãn*."), "",
             "| Chủ đề lớn | Số chủ đề con | Số bài | Cụm lẫn nhãn |", "|---|---|---|---|",
             *(f"| {g['label']} | {g['n_topics']} | {g['n_articles']} | {sum(t['mixed'] for t in g['topics'])} |"
               for g in tree), "",
             "## Danh sách cụm", "",
             "Tên cụm là 3 từ khoá đặc trưng nhất, do máy ghép. Tỉ lệ là phần bài trong cụm mang nhãn chính đó.", "",
             "| Cụm | Tên | Từ khoá | Số bài | Nhãn chính | Tỉ lệ |", "|---|---|---|---|---|---|"]
    for t in (t for g in tree for t in g["topics"]):
        lines.append(f"| {t['id']} | {t['name']} | {', '.join(t['keywords'])} | {t['n_articles']} | {t['label']} | "
                     f"{t['label_share']:.0%}{' (lẫn nhãn)' if t['mixed'] else ''} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    from docclass.search import SemanticIndex, index_dir

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=None, help="Số bài lấy mẫu để tìm cụm (mặc định: toàn bộ chỉ mục)")
    ap.add_argument("--min-cluster-size", type=int, default=None,
                    help="Lớn hơn thì ít cụm hơn, cụm rộng hơn (mặc định khoảng 0,3%% số bài)")
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    ap.add_argument("--index", type=Path, default=None)
    ap.add_argument("--reports", type=Path, default=config.REPORTS_DIR)
    a = ap.parse_args(argv)

    d = Path(a.index or index_dir())
    info, ids, sample = build_topics(SemanticIndex.load(d), a.n, a.min_cluster_size, a.min_samples)
    save_topics(info, ids, d)
    a.reports.mkdir(parents=True, exist_ok=True)
    (a.reports / "topics.md").write_text(to_markdown(info), encoding="utf-8")
    (a.reports / "topics_summary.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        plot_topics(sample, info, a.reports / "figures" / "topics_hdbscan.png")
    except ModuleNotFoundError as exc:  # image Docker không có matplotlib (chỉ nằm trong requirements-dev.txt)
        log.warning("Bỏ qua hình (%s); cụm và báo cáo vẫn được lưu.", exc)
    print(f"{info['n_topics']} cụm, nhiễu {info['sample_noise_ratio']:.1%}, gán {info['assigned_ratio']:.1%} "
          f"trong {len(ids)} bài -> {d}")
    return info


if __name__ == "__main__":
    main()
