"""Baseline: TF-IDF (1-2 gram) + Logistic Regression, mô hình phẳng 4 lớp."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from docclass.text import clean_text


def build_vectorizer(max_features: int = 300_000, min_df: int = 2, ngram_max: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, ngram_max), min_df=min_df,
                           max_df=0.9, max_features=max_features, sublinear_tf=True,
                           strip_accents="unicode", token_pattern=r"(?u)\b\w[\w']*\b")


def build_baseline(max_features: int = 300_000, min_df: int = 2, ngram_max: int = 2, C: float = 8.0,
                   max_iter: int = 1000, **_) -> Pipeline:
    """Pipeline nhận text thô, có predict_proba. Tham số lấy từ mục `baseline` của params.yaml."""
    return Pipeline([
        ("tfidf", build_vectorizer(max_features, min_df, ngram_max)),
        ("clf", LogisticRegression(C=C, max_iter=max_iter)),
    ])


def get_vectorizer(model) -> TfidfVectorizer | None:
    """Lấy TF-IDF từ pipeline (None với DistilBERT)."""
    if isinstance(model, Pipeline) and "tfidf" in model.named_steps:
        return model.named_steps["tfidf"]
    return None


def unigram_vocab(model) -> set[str] | None:
    vec = get_vectorizer(model)
    return {t for t in vec.vocabulary_ if " " not in t} if vec is not None else None
