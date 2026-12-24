"""Sinh từ điển tin tức cho luật từ lạ của model Transformer -> src/docclass/resources/news_vocab.txt.

Chỉ dùng tập train, lấy từ xuất hiện trong ít nhất 2 bài. Chạy lại khi dữ liệu train đổi nhiều:
    PYTHONPATH=src python scripts/build_news_vocab.py
"""
from collections import Counter
from pathlib import Path

from docclass.data import load_processed
from docclass.text import clean_text, tokenize

OUT = Path(__file__).parents[1] / "src" / "docclass" / "resources" / "news_vocab.txt"

if __name__ == "__main__":
    df = Counter(w for t in load_processed("train")["text"] for w in set(tokenize(clean_text(t))))
    words = sorted(w for w, n in df.items() if n >= 2)
    OUT.write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"{len(words)} từ -> {OUT}")
