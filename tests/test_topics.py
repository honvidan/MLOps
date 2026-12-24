"""Phân cụm kho bài và đặt tên cụm (docclass.topics), tên cụm trong /search và /topics."""
import numpy as np
import pandas as pd
import pytest

from docclass import topics
from docclass.search import SemanticIndex, TfidfEncoder

WORDS = {
    ("Sports", "baseball"): "yankees sox baseball inning pitcher homer",
    ("Sports", "tennis"): "tennis hewitt wimbledon serve seeded racket",
    ("Business", "oil"): "crude oil barrel opec petroleum refinery",
    ("Sci/Tech", "space"): "nasa spacecraft moon orbit telescope astronaut",
}


@pytest.fixture(scope="module")
def index() -> SemanticIndex:
    rng = np.random.default_rng(0)
    rows = [(label, " ".join(rng.choice(words.split(), size=6)) + " today")
            for (label, _), words in WORDS.items() for _ in range(40)]
    articles = pd.DataFrame({"article_id": [f"t-{i}" for i in range(len(rows))], "title": "",
                             "text": [r[1] for r in rows], "label": [r[0] for r in rows], "split": "test"})
    return SemanticIndex.build(articles, encoder=TfidfEncoder(dim=8, min_df=1))


@pytest.fixture(scope="module")
def built(index):
    return topics.build_topics(index, min_cluster_size=15, min_samples=3)


def test_finds_topics_and_names_them_by_distinctive_words(index, built):
    info, ids, sample = built
    assert info["n_topics"] >= 4 and len(ids) == len(index) == len(sample)
    for t in info["topics"]:
        group = next(w for w in WORDS.values() if t["keywords"][0] in w.split())
        assert set(t["name"].split(" · ")) <= set(group.split())  # không lẫn từ của cụm khác, không có từ chung "today"
        assert t["label_share"] == 1.0
    assert {t["label"] for t in info["topics"]} == {"Sports", "Business", "Sci/Tech"}


def test_outlier_is_left_unassigned():
    vectors = np.array([[1, 0, 0], [0.99, 0.14, 0], [0, 1, 0], [0.14, 0.99, 0], [0, 0, 1]], dtype=np.float32)
    ids = topics.assign_all(vectors, np.array([0, 1, 2, 3]), np.array([0, 0, 1, 1]), keep=1.0)
    assert ids.tolist() == [0, 0, 1, 1, topics.NOISE]


def test_clustered_articles_keep_their_id_and_the_rest_go_to_nearest_center(index, built):
    info, ids, sample = built
    clustered = (sample["topic"] != topics.NOISE).to_numpy()
    assert ids[clustered].tolist() == sample["topic"][clustered].tolist()
    info, ids, sample = topics.build_topics(index, n=80, min_cluster_size=8, min_samples=3)
    assert len(sample) == 80 and len(ids) == len(index)
    assert info["n_topics"] >= 3 and info["assign_agreement"] > 0.5
    assert (ids != topics.NOISE).sum() > 80 * 0.9  # bài ngoài mẫu cũng được gán


def test_all_noise_gives_no_topics():
    vectors = np.eye(3, dtype=np.float32)
    assert (topics.assign_all(vectors, np.arange(3), np.full(3, topics.NOISE)) == topics.NOISE).all()


def test_search_hits_carry_topic_until_index_is_rebuilt(index, built, tmp_path):
    info, ids, _ = built
    d = index.save(tmp_path / "idx")
    assert SemanticIndex.load(d).search("oil barrel", k=1)[0]["topic"] is None  # chưa phân cụm
    topics.save_topics(info, ids, d)
    loaded = SemanticIndex.load(d)
    names = {h["topic"] for h in loaded.search("crude oil barrel", k=5)} - {None}
    assert names and all(set(n.split(" · ")) <= set(WORDS["Business", "oil"].split()) for n in names)
    loaded.meta["built_at"] = "2030-01-01T00:00:00+00:00"  # dựng lại chỉ mục: cụm cũ không còn khớp bài
    loaded.save(d)
    assert SemanticIndex.load(d).topics == {}


def _topic(id_, label, share, n):
    return {"id": id_, "name": f"t{id_}", "keywords": [f"t{id_}"], "label": label, "label_share": share,
            "n_sample": n, "n_articles": n}


def test_tree_groups_topics_under_main_label_and_flags_mixed():
    tree = topics.topic_tree([_topic(0, "Sports", 0.99, 5), _topic(1, "Business", 0.5, 7), _topic(2, "Sports", 0.7, 9)])
    assert [g["label"] for g in tree] == ["World", "Sports", "Business", "Sci/Tech"]  # nhãn không có cụm vẫn hiện
    sports = tree[1]
    assert (sports["n_topics"], sports["n_articles"]) == (2, 14)
    assert [t["id"] for t in sports["topics"]] == [2, 0]  # nhiều bài đứng trước
    assert [t["mixed"] for t in sports["topics"]] == [False, False]  # đúng 70% thì chưa tính là lẫn
    assert tree[2]["topics"][0]["mixed"] is True
    assert tree[0]["topics"] == [] and tree[0]["n_articles"] == 0


def test_representatives_are_nearest_to_center_without_duplicate_texts():
    vectors = np.array([[1, 0], [1, 0], [0.8, 0.6], [0.8, -0.6], [0, 1]], dtype=np.float32)
    ids = np.array([0, 0, 0, 0, 1])
    texts = ["same", "same", "b", "c", "other"]
    rows = topics.representatives(vectors, ids, 0, texts, k=5)
    assert rows[0] == 0 and sorted(rows) == [0, 2, 3]  # bỏ bản trùng, không lấy bài của cụm khác
    assert topics.representatives(vectors, ids, 0, texts, k=1) == [0]
    assert topics.representatives(vectors, ids, 9, texts, k=5) == []


def test_new_text_gets_topic_only_when_neighbours_agree(index, built, tmp_path):
    info, ids, _ = built
    assert index.assign_topic("crude oil barrel opec") is None  # chưa phân cụm
    topics.save_topics(info, ids, index.save(tmp_path / "idx"))
    loaded = SemanticIndex.load(tmp_path / "idx")
    hit = loaded.assign_topic("crude oil barrel opec petroleum", k=5)
    assert hit["topic"]["label"] == "Business" and hit["support"] >= 0.5
    assert loaded.assign_topic("crude oil barrel opec petroleum", k=5, min_support=1.01) is None
    with pytest.raises(ValueError):
        loaded.assign_topic("  ")
    loaded.topic_ids = np.full(len(loaded), topics.NOISE)  # mọi bài lân cận đều không thuộc cụm nào
    assert loaded.assign_topic("crude oil barrel opec petroleum", k=5) is None


def test_report_and_figure(built, tmp_path):
    info, _, sample = built
    md = topics.to_markdown(info)
    assert all(t["name"] in md for t in info["topics"])
    assert "lẫn nhãn" not in md.split("| Cụm |")[1]
    info = {**info, "topics": [{**t, "label_share": 0.5} for t in info["topics"]]}
    assert "lẫn nhãn" in topics.to_markdown(info).split("| Cụm |")[1]
    assert topics.plot_topics(sample, info, tmp_path / "topics.png").stat().st_size > 0


def test_topics_endpoint(trained, index, built, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as main
    from docclass import config
    monkeypatch.setattr(config, "FEEDBACK_DB", tmp_path / "fb.db")
    monkeypatch.setenv("SEARCH_INDEX_DIR", str(tmp_path / "idx"))
    index.save(tmp_path / "idx")
    main.state.clear()
    with TestClient(main.app) as c:
        assert c.get("/topics").status_code == 503
        assert c.get("/topics/tree").status_code == 503
        assert c.post("/topics/assign", json={"text": "nasa moon"}).status_code == 503
        assert c.get("/topics/0/examples").status_code == 503
        topics.save_topics(built[0], built[1], tmp_path / "idx")
        main.state.pop("search")
        body = c.get("/topics").json()
        assert body["n_topics"] == built[0]["n_topics"]
        sizes = [t["n_articles"] for t in body["topics"]]
        assert sizes == sorted(sizes, reverse=True)
        assert {t["label"] for t in c.get("/topics", params={"label": "Business"}).json()["topics"]} == {"Business"}
        assert c.get("/topics", params={"label": "Politics"}).status_code == 422
        hit = c.post("/search", json={"query": "nasa moon orbit", "k": 1}).json()["results"][0]
        assert hit["topic"] and hit["topic_label"] == "Sci/Tech"

        got = c.post("/topics/assign", json={"text": "nasa moon orbit telescope"}).json()
        assert got["topic"]["label"] == "Sci/Tech" and 0.5 <= got["support"] <= 1
        assert c.post("/topics/assign", json={"text": "   "}).status_code == 422

        tree = c.get("/topics/tree").json()
        assert [g["label"] for g in tree["groups"]] == config.LABELS
        assert sum(g["n_topics"] for g in tree["groups"]) == tree["n_topics"] == body["n_topics"]
        oil = tree["groups"][config.LABELS.index("Business")]["topics"][0]
        found = c.get(f"/topics/{oil['id']}/examples", params={"k": 3}).json()
        assert found["topic"]["id"] == oil["id"] and len(found["examples"]) == 3
        assert {e["label"] for e in found["examples"]} == {"Business"}
        assert c.get("/topics/9999/examples").status_code == 404
        assert c.get(f"/topics/{oil['id']}/examples", params={"k": 0}).status_code == 422
    main.state.clear()
