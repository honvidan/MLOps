"""Semantic search: chỉ mục vector + tìm bài gần nhất theo cosine similarity (docclass.search, /search)."""
import numpy as np
import pandas as pd
import pytest

from docclass import search
from docclass.search import HFEncoder, SemanticIndex, TfidfEncoder

DOCS = [
    ("Sports", "Striker scores twice as United beat Chelsea in the Premier League match"),
    ("Sports", "Coach praises goalkeeper after league match ends in a late goal"),
    ("Sports", "Tennis champion wins the final set to claim the Open title"),
    ("Business", "Oil prices climb as investors worry about supply and stocks fall"),
    ("Business", "Shares of the bank rose after quarterly profit beat market forecasts"),
    ("Business", "Central bank raises interest rates to slow inflation and the dollar gains"),
    ("Sci/Tech", "Microsoft releases a security update for Windows software flaw"),
    ("Sci/Tech", "Google unveils a new search engine feature for internet users"),
    ("Sci/Tech", "NASA telescope captures images of a distant galaxy in space"),
    ("World", "Bomb attack in Baghdad kills people as troops fight insurgents"),
    ("World", "Iran says talks on its nuclear program will resume with European ministers"),
    ("World", "President meets prime minister for peace talks in the capital"),
]


@pytest.fixture
def articles() -> pd.DataFrame:
    return pd.DataFrame({"article_id": [f"t-{i}" for i in range(len(DOCS))], "title": [d[1][:30] for d in DOCS],
                         "text": [d[1] for d in DOCS], "label": [d[0] for d in DOCS], "split": "test"})


@pytest.fixture
def tfidf_index(articles) -> SemanticIndex:
    return SemanticIndex.build(articles, encoder=TfidfEncoder(dim=8, min_df=1))


def test_search_returns_nearest_by_cosine(tfidf_index):
    hits = tfidf_index.search("goalkeeper league match goal", k=3)
    assert len(hits) == 3 and hits[0]["label"] == "Sports"
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True) and all(-1.0001 <= s <= 1.0001 for s in scores)
    assert [h["rank"] for h in hits] == [1, 2, 3]
    assert {"article_id", "title", "text", "label"} <= set(hits[0])


def test_k_is_capped_and_empty_query_rejected(tfidf_index):
    assert len(tfidf_index.search("bank", k=50)) == len(DOCS)
    with pytest.raises(ValueError):
        tfidf_index.search("   ")


def test_vectors_are_unit_length(tfidf_index):
    norms = np.linalg.norm(tfidf_index.vectors, axis=1)
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-4)


def test_save_load_roundtrip(tfidf_index, tmp_path):
    out = tfidf_index.save(tmp_path / "idx")
    assert {"vectors.npy", "articles.csv", "meta.json", "tfidf.joblib"} <= {p.name for p in out.iterdir()}
    loaded = SemanticIndex.load(out)
    assert loaded.meta["encoder"] == "tfidf" and len(loaded) == len(DOCS)
    a = [h["article_id"] for h in tfidf_index.search("oil prices stocks", k=3)]
    b = [h["article_id"] for h in loaded.search("oil prices stocks", k=3)]
    assert a == b


def test_load_missing_index(tmp_path):
    with pytest.raises(FileNotFoundError):
        SemanticIndex.load(tmp_path / "nothing")


def test_auto_falls_back_to_tfidf(monkeypatch):
    def boom(self, texts):
        raise OSError("no network")
    monkeypatch.setattr(HFEncoder, "encode", boom)
    assert isinstance(search.make_encoder("auto"), TfidfEncoder)
    with pytest.raises(ValueError):
        search.make_encoder("word2vec")


def test_hf_encoder_mean_pooling_with_tiny_checkpoint(tmp_path, articles):
    pytest.importorskip("transformers")
    from scripts.make_tiny_distilbert import build
    ckpt = build(tmp_path / "ckpt", articles["text"].tolist(), vocab_size=300, dim=32, layers=1)
    enc = HFEncoder(checkpoint=str(ckpt), max_length=32)
    v = enc.encode(["short text", "a much longer text about oil prices and stocks"])
    assert v.shape == (2, 32) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    idx = SemanticIndex.build(articles, encoder=enc)
    loaded = SemanticIndex.load(idx.save(tmp_path / "idx"))
    assert loaded.meta["encoder"] == "minilm" and loaded.meta["checkpoint"] == str(ckpt)
    assert len(loaded.search("oil prices", k=3)) == 3


# ---------------------------------------------------------------- API
@pytest.fixture
def api_client(trained, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as main
    from docclass import config
    monkeypatch.setattr(config, "FEEDBACK_DB", tmp_path / "fb.db")
    monkeypatch.setenv("SEARCH_INDEX_DIR", str(tmp_path / "idx"))
    main.state.clear()
    with TestClient(main.app) as c:
        yield c
    main.state.clear()


def test_search_endpoint(api_client, tfidf_index, tmp_path):
    assert api_client.post("/search", json={"query": "bomb Iran kill people"}).status_code == 503
    tfidf_index.save(tmp_path / "idx")
    r = api_client.post("/search", json={"query": "bomb Iran kill people", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["encoder"] == "tfidf" and body["index_size"] == len(DOCS) and len(body["results"]) == 3
    assert body["results"][0]["label"] == "World"
    assert api_client.post("/search", json={"query": ""}).status_code == 422
    assert api_client.post("/search", json={"query": "x", "k": 11}).status_code == 422
