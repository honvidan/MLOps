"""Tạo checkpoint DistilBERT tí hon (khởi tạo ngẫu nhiên, vài trăm nghìn tham số) để chạy thử pipeline
khi không có mạng tới HuggingFace Hub hoặc cần CI nhanh. KHÔNG dùng cho kết quả báo cáo.

    python scripts/make_tiny_distilbert.py --out .cache/tiny-distilbert
    python -m docclass.train_distilbert --checkpoint .cache/tiny-distilbert --train-sample 4000
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def build(out: Path, texts, vocab_size: int = 8000, dim: int = 64, layers: int = 2) -> Path:
    import transformers
    from transformers import BertTokenizerFast, DistilBertConfig, DistilBertForSequenceClassification

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = Counter(w for t in texts for w in re.findall(r"\w+|[^\w\s]", str(t).lower()))
    words = SPECIAL + [w for w, _ in counts.most_common(vocab_size - len(SPECIAL))]
    (out / "vocab.txt").write_text("\n".join(words))
    if int(transformers.__version__.split(".")[0]) >= 5:
        tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(words)}, do_lower_case=True)
    else:
        tok = BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(out)
    cfg = DistilBertConfig(vocab_size=len(words), dim=dim, hidden_dim=dim * 4, n_layers=layers,
                           n_heads=4, max_position_embeddings=512, num_labels=4)
    DistilBertForSequenceClassification(cfg).save_pretrained(out)
    print(f"tiny DistilBERT -> {out} (vocab {len(words)}, dim {dim}, {layers} layers)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".cache/tiny-distilbert")
    ap.add_argument("--vocab-from", default="data/processed/train.csv")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    a = ap.parse_args()
    texts = pd.read_csv(a.vocab_from, usecols=["text"], keep_default_na=False)["text"]
    build(Path(a.out), texts, a.vocab_size, a.dim, a.layers)


if __name__ == "__main__":
    main()
