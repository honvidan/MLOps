"""Hình chiếu 2D TF-IDF / DistilBERT cho slide (docclass.projection)."""
import json

import numpy as np
import pytest

from docclass import projection

TOPIC_WORDS = {
    "World": "minister election government troops capital president talks",
    "Sports": "match goal striker league coach season championship",
    "Business": "shares stocks profit market investors oil prices",
    "Sci/Tech": "software internet computer chip microsoft google space",
}


def _corpus(n_per_label: int = 12):
    rng = np.random.default_rng(0)
    texts, labels = [], []
    for lab, words in TOPIC_WORDS.items():
        vocab = words.split()
        for _ in range(n_per_label):
            texts.append(" ".join(rng.choice(vocab, size=8)))
            labels.append(lab)
    return texts, labels


def test_tfidf_only_when_no_distilbert(tmp_path):
    texts, labels = _corpus()
    out = tmp_path / "reports" / "figures"
    summary = projection.run(texts, labels, out_dir=out, models_dir=tmp_path / "models")
    assert (out / "projection_tfidf.png").exists()
    assert not (out / "projection_distilbert.png").exists() and not (out / "projection_2d.png").exists()
    assert "skipped" in summary["panels"]["distilbert"]
    saved = json.loads((tmp_path / "reports" / "projection_summary.json").read_text())
    assert saved["panels"]["tfidf"]["silhouette_cosine"] > 0  # chủ đề tổng hợp tách được
    assert "không mang ý nghĩa" in saved["axis_note"]


def test_project_2d_shape():
    texts, labels = _corpus(5)
    X, _ = projection.tfidf_space(texts)
    xy = projection.project_2d(X)
    assert xy.shape == (len(texts), 2)
    assert projection.silhouette(X, ["World"] * len(texts)) is None


@pytest.mark.slow
def test_distilbert_panel_with_tiny_checkpoint(tmp_path):
    pytest.importorskip("transformers")
    from docclass.transformer import TransformerClassifier
    from scripts.make_tiny_distilbert import build

    texts, labels = _corpus(6)
    ckpt = build(tmp_path / "ckpt", texts, vocab_size=200, dim=32, layers=1)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    clf = TransformerClassifier(AutoModelForSequenceClassification.from_pretrained(ckpt),
                                AutoTokenizer.from_pretrained(ckpt), list(TOPIC_WORDS), max_length=32)
    clf.save(tmp_path / "models" / "distilbert")
    out = tmp_path / "reports" / "figures"
    summary = projection.run(texts, labels, out_dir=out, models_dir=tmp_path / "models")
    assert (out / "projection_distilbert.png").exists() and (out / "projection_2d.png").exists()
    assert "silhouette_cosine" in summary["panels"]["distilbert"]
