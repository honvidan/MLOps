"""Tìm kiếm theo ngữ nghĩa (semantic search) trên các bài AG News có trong dữ liệu của hệ thống.

Đây là tính năng thứ hai, độc lập với phân loại, và **không train lại gì**. Mô hình phân loại sau khi train chỉ
lưu trọng số, không lưu bài báo, nên muốn tìm bài thì phải mã hoá sẵn toàn bộ bài trong dữ liệu thành vector
(chỉ mục), lưu kèm nội dung bài. Khi người dùng nhập một câu hoặc vài từ khoá, chỉ cần mã hoá câu đó rồi lấy
các bài có cosine similarity cao nhất.

    python -m docclass.search build                     # hoặc: make search-index (train + val + test đã làm sạch)
    python -m docclass.search build --encoder tfidf     # không cần tải model
    python -m docclass.search query "oil prices rise after OPEC cuts output" -k 5

Encoder (chọn bằng `--encoder` hoặc biến môi trường `SEARCH_ENCODER`, mặc định `auto`):
- `minilm`: `sentence-transformers/all-MiniLM-L6-v2` qua `transformers` (không thêm thư viện mới), 384 chiều,
  mean pooling, chạy được trên CPU, model khoảng 90 MB. Model này được train riêng để so độ giống nhau giữa các
  câu, nên bắt được bài cùng nghĩa dù khác từ. Đổi checkpoint bằng `SEARCH_CHECKPOINT`.
- `tfidf`: TF-IDF 1-2 gram (50 nghìn đặc trưng) + TruncatedSVD 256 chiều (LSA). Không cần mạng hay torch,
  nhưng chủ yếu khớp theo từ.
- `auto`: thử `minilm`, nếu không có torch/transformers hoặc không tải được model thì dùng `tfidf`.

Không dùng vector `[CLS]` của DistilBERT đã fine-tune: vector đó được train để dồn bài về 4 chủ đề, nên hai bài
cùng chủ đề Sports nhưng khác hẳn nội dung vẫn nằm sát nhau, không hợp để tìm bài gần nghĩa.

Chỉ mục nằm ở `models/search_index/` (đổi bằng `SEARCH_INDEX_DIR`): `vectors.npy` (float16, đã chuẩn hoá L2),
`articles.csv`, `meta.json` và `tfidf.joblib` nếu dùng encoder `tfidf`. Query và chỉ mục phải dùng cùng encoder,
nên encoder được ghi trong `meta.json` và nạp lại đúng loại khi phục vụ.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from docclass import config

log = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = "sentence-transformers/all-MiniLM-L6-v2"
ENCODERS = ("auto", "minilm", "tfidf")


def index_dir() -> Path:
    return Path(os.getenv("SEARCH_INDEX_DIR", config.MODELS_DIR / "search_index"))


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


# ---------------------------------------------------------------- encoder
class TfidfEncoder:
    """TF-IDF + TruncatedSVD (LSA). Cần fit trên chính kho bài cần tìm.

    Lưu ma trận chiếu dạng float32, liền bộ nhớ (`vocab x dim`) để mã hoá một câu chỉ mất khoảng 1 ms."""
    name = "tfidf"

    def __init__(self, dim: int = 256, max_features: int = 50_000, min_df: int = 2):
        self.dim, self.max_features, self.min_df = dim, max_features, min_df
        self.vectorizer = None
        self.projection: np.ndarray | None = None

    def fit(self, texts: list[str]) -> TfidfEncoder:
        from sklearn.decomposition import TruncatedSVD

        from docclass.models import build_vectorizer

        self.vectorizer = build_vectorizer(max_features=self.max_features, min_df=self.min_df)
        X = self.vectorizer.fit_transform(texts)
        k = max(1, min(self.dim, X.shape[1] - 1, X.shape[0] - 1))
        svd = TruncatedSVD(k, random_state=config.RANDOM_STATE).fit(X)
        self.projection = np.ascontiguousarray(svd.components_.T, dtype=np.float32)
        self.dim = k
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None or self.projection is None:
            raise RuntimeError("TfidfEncoder chưa fit")
        X = self.vectorizer.transform(list(texts)).astype(np.float32)
        return _l2(X @ self.projection)

    def describe(self) -> dict:
        return {"encoder": self.name, "dim": self.dim, "max_features": self.max_features}

    def save(self, out_dir: Path) -> None:
        import joblib
        joblib.dump({"vectorizer": self.vectorizer, "projection": self.projection}, Path(out_dir) / "tfidf.joblib")

    @classmethod
    def load(cls, out_dir: Path, meta: dict) -> TfidfEncoder:
        import joblib
        enc = cls(dim=int(meta.get("dim", 256)), max_features=int(meta.get("max_features", 50_000)))
        obj = joblib.load(Path(out_dir) / "tfidf.joblib")
        enc.vectorizer, enc.projection = obj["vectorizer"], obj["projection"]
        return enc


class HFEncoder:
    """Sentence embedding từ một checkpoint HuggingFace: mean pooling trên token (bỏ padding) rồi chuẩn hoá L2."""
    name = "minilm"

    def __init__(self, checkpoint: str | None = None, max_length: int = 128, batch_size: int = 64,
                 device: str | None = None):
        self.checkpoint = checkpoint or os.getenv("SEARCH_CHECKPOINT", DEFAULT_CHECKPOINT)
        self.max_length, self.batch_size = int(max_length), int(batch_size)
        self.device = device or os.getenv("SEARCH_DEVICE", "cpu")
        self._model = self._tokenizer = None
        self.dim: int | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self._model = AutoModel.from_pretrained(self.checkpoint).to(self.device).eval()
        self.dim = int(self._model.config.hidden_size if hasattr(self._model.config, "hidden_size")
                       else self._model.config.dim)

    def fit(self, texts: list[str]) -> HFEncoder:
        self._load()
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        self._load()
        texts = [str(t) for t in texts]
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                enc = self._tokenizer(texts[i:i + self.batch_size], truncation=True, padding=True,
                                      max_length=self.max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
                hidden = self._model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                out.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).float().cpu().numpy())
        if not out:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        return _l2(np.concatenate(out))

    def describe(self) -> dict:
        return {"encoder": self.name, "checkpoint": self.checkpoint, "dim": self.dim,
                "max_length": self.max_length}

    def save(self, out_dir: Path) -> None:  # model lấy lại theo checkpoint ghi trong meta.json
        return None

    @classmethod
    def load(cls, out_dir: Path, meta: dict) -> HFEncoder:
        return cls(checkpoint=meta.get("checkpoint"), max_length=int(meta.get("max_length", 128)))


def make_encoder(name: str | None = None):
    """`auto` thử MiniLM (kiểm tra bằng cách mã hoá 1 câu), lỗi thì quay về TF-IDF."""
    name = (name or os.getenv("SEARCH_ENCODER", "auto")).lower()
    if name not in ENCODERS:
        raise ValueError(f"encoder phải thuộc {ENCODERS}")
    if name == "tfidf":
        return TfidfEncoder()
    enc = HFEncoder()
    if name == "minilm":
        return enc
    try:
        enc.encode(["warm up"])
        return enc
    except Exception as exc:  # không có torch/transformers, không có mạng, checkpoint lỗi...
        log.warning("Không dùng được %s (%s: %s); chuyển sang TF-IDF + SVD.", enc.checkpoint,
                    type(exc).__name__, exc)
        return TfidfEncoder()


# ---------------------------------------------------------------- chỉ mục
class SemanticIndex:
    """Vector đã chuẩn hoá L2 của mọi bài + nội dung bài. Tìm bằng tích vô hướng (= cosine similarity)."""

    COLUMNS = ["article_id", "title", "text", "label", "split"]

    def __init__(self, vectors: np.ndarray, articles: pd.DataFrame, encoder, meta: dict | None = None):
        if len(vectors) != len(articles):
            raise ValueError("Số vector và số bài không khớp")
        self.vectors = _l2(vectors)
        self.articles = articles.reset_index(drop=True)
        self.encoder = encoder
        self.meta = meta or {}
        self.topics: dict[int, dict] = {}  # cụm chủ đề từ `make topics` (tuỳ chọn), xem docclass.topics
        self.topic_ids: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.articles)

    @classmethod
    def build(cls, articles: pd.DataFrame, encoder=None, batch_log: int = 20_000) -> SemanticIndex:
        articles = articles.reset_index(drop=True)
        enc = encoder if encoder is not None and not isinstance(encoder, str) else make_encoder(encoder)
        texts = articles["text"].astype(str).tolist()
        enc.fit(texts)
        parts = []
        for i in range(0, len(texts), batch_log):
            parts.append(enc.encode(texts[i:i + batch_log]))
            log.info("Đã mã hoá %d/%d bài", min(i + batch_log, len(texts)), len(texts))
        vectors = np.concatenate(parts) if parts else np.zeros((0, 1), dtype=np.float32)
        meta = {**enc.describe(), "n_articles": len(articles), "built_at": datetime.now(timezone.utc).isoformat(),
                "splits": sorted(articles["split"].unique().tolist()) if "split" in articles else []}
        return cls(vectors, articles, enc, meta)

    def topic_of(self, row: int) -> dict | None:
        """Cụm của một bài; None nếu chưa phân cụm hoặc bài không thuộc cụm nào."""
        return None if self.topic_ids is None else self.topics.get(int(self.topic_ids[row]))

    def assign_topic(self, text: str, k: int = 15, min_support: float = 0.5) -> dict | None:
        """Chủ đề con của một bài mới: cụm được nhiều bài nhất trong `k` bài gần nhất ủng hộ.

        None khi chưa phân cụm, hoặc cụm đó chiếm dưới `min_support` số bài lân cận (bài không rõ chủ đề con)."""
        from docclass.text import normalize_text

        text = normalize_text(text)
        if not text.strip():
            raise ValueError("text rỗng")
        if self.topic_ids is None or not self.topics:
            return None
        k = min(k, len(self))
        scores = self.vectors @ self.encoder.encode([text])[0]
        near = self.topic_ids[np.argpartition(-scores, k - 1)[:k]]
        found, counts = np.unique(near[near >= 0], return_counts=True)
        if not len(found) or counts.max() / k < min_support:
            return None
        best = counts.argmax()
        return {"topic": self.topics[int(found[best])], "support": float(counts[best] / k)}

    def topic_examples(self, topic_id: int, k: int = 5) -> list[dict]:
        """Các bài tiêu biểu (gần tâm nhất) của một cụm."""
        from docclass.topics import representatives

        if self.topic_ids is None:
            return []
        rows = representatives(self.vectors, self.topic_ids, topic_id, self.articles["text"].tolist(), k)
        return self.articles.iloc[rows][["article_id", "title", "text", "label"]].astype(str).to_dict("records")

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not str(query).strip():
            raise ValueError("query rỗng")
        k = max(1, min(int(k), len(self)))
        q = self.encoder.encode([str(query)])[0]
        scores = self.vectors @ q
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        rows = self.articles.iloc[top]
        hits = []
        for r, (i, (_, row)) in enumerate(zip(top, rows.iterrows())):
            topic = self.topic_of(i) or {}
            hits.append({"rank": r + 1, "score": float(scores[i]), "topic": topic.get("name"),
                         "topic_label": topic.get("label"), **{c: str(row[c]) for c in self.COLUMNS if c in row}})
        return hits

    def save(self, out_dir: Path | None = None) -> Path:
        out = Path(out_dir or index_dir())
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors.astype(np.float16))
        self.articles.to_csv(out / "articles.csv", index=False)
        self.encoder.save(out)
        (out / "meta.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, out_dir: Path | None = None) -> SemanticIndex:
        d = Path(out_dir or index_dir())
        if not (d / "meta.json").exists():
            raise FileNotFoundError(f"Chưa có chỉ mục tìm kiếm ở {d}. Chạy `make search-index` trước.")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        enc_cls = TfidfEncoder if meta.get("encoder") == "tfidf" else HFEncoder
        encoder = enc_cls.load(d, meta)
        articles = pd.read_csv(d / "articles.csv", keep_default_na=False, dtype=str)
        vectors = np.load(d / "vectors.npy").astype(np.float32)
        idx = cls(vectors, articles, encoder, meta)
        from docclass.topics import load_topics
        loaded = load_topics(d, meta, len(idx))
        if loaded:
            idx.topics, idx.topic_ids = {t["id"]: t for t in loaded[0]["topics"]}, loaded[1]
        return idx


def articles_from_dataset(splits: tuple[str, ...] = ("train", "val", "test"), sample: int | None = None,
                          data_dir: Path | None = None) -> pd.DataFrame:
    """Gom các bài đã làm sạch (data/processed) thành bảng `article_id, title, text, label, split`."""
    from docclass.data import download_data, load_processed, run_prepare, stratified_sample

    if not (Path(data_dir or config.PROCESSED_DIR) / "test.csv").exists():
        download_data()
        run_prepare(data_dir)
    frames = []
    for split in splits:
        df = load_processed(split, data_dir)
        frames.append(pd.DataFrame({
            "article_id": [f"{split}-{i}" for i in range(len(df))],
            "title": df["title"].astype(str) if "title" in df else "",
            "text": df["text"].astype(str), "label": df["label"].astype(str), "split": split,
        }))
    articles = pd.concat(frames, ignore_index=True)
    return stratified_sample(articles, sample) if sample else articles


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description="Semantic search trên AG News")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Dựng chỉ mục vector")
    b.add_argument("--encoder", choices=ENCODERS, default=None)
    b.add_argument("--splits", default="train,val,test")
    b.add_argument("--sample", type=int, default=None, help="Chỉ lấy N bài (phân tầng) để thử nhanh")
    b.add_argument("--out", type=Path, default=None)
    q = sub.add_parser("query", help="Tìm thử một câu")
    q.add_argument("text")
    q.add_argument("-k", type=int, default=5)
    q.add_argument("--index", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        articles = articles_from_dataset(tuple(s.strip() for s in a.splits.split(",") if s.strip()), a.sample)
        idx = SemanticIndex.build(articles, encoder=a.encoder)
        print(f"{len(idx)} bài, encoder {idx.meta['encoder']} -> {idx.save(a.out)}")
    else:
        idx = SemanticIndex.load(a.index)
        for hit in idx.search(a.text, k=a.k):
            topic = f" | {hit['topic']}" if hit["topic"] else ""
            print(f"{hit['rank']}. [{hit['score']:.3f}] ({hit['label']}{topic}) {hit['text'][:160]}")


if __name__ == "__main__":
    main()
