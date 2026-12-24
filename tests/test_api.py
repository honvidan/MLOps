"""Integration test các endpoint FastAPI."""
import pytest
from fastapi.testclient import TestClient

from docclass import config
from docclass.ood import load_ood_samples


@pytest.fixture(scope="module")
def client(trained, tmp_path_factory):
    import api.main as main
    from docclass import config
    old = config.FEEDBACK_DB
    config.FEEDBACK_DB = tmp_path_factory.mktemp("fb") / "feedback.db"
    main.state.clear()
    with TestClient(main.app) as c:
        yield c
    config.FEEDBACK_DB = old


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    r = client.get("/model/info").json()
    assert set(r["labels"]) == {"World", "Sports", "Business", "Sci/Tech"}
    assert r["routing"]["unknown"] == "human-review"
    assert r["champion"] in config.MODEL_NAMES


def test_predict_in_domain(client, clear_examples):
    r = client.post("/predict", json={"text": clear_examples["Sports"], "doc_id": "d1"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "Sports" and body["route_to"] == "sports-desk"
    assert body["doc_id"] == "d1" and len(body["request_id"]) == 32
    assert not body["is_out_of_domain"] and len(body["top_k"]) == 3


def test_predict_out_of_domain(client):
    r = client.post("/predict", json={"text": "asdkj qwpeoi zmxncb vbnmlk poiuyt"}).json()
    assert r["label"] == "unknown" and r["route_to"] == "human-review" and r["is_out_of_domain"]


def test_ood_majority_flagged(client):
    res = client.post("/predict/batch", json={"documents": [{"text": t} for t in load_ood_samples()]}).json()
    rate = sum(p["label"] == "unknown" for p in res["predictions"]) / len(res["predictions"])
    assert rate >= 0.5


def test_batch(client, clear_examples):
    docs = [{"text": t, "doc_id": k} for k, t in clear_examples.items()]
    r = client.post("/predict/batch", json={"documents": docs})
    assert r.status_code == 200
    assert [p["label"] for p in r.json()["predictions"]] == list(clear_examples)


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "x" * 20_001}, {}, {"documents": []}])
def test_validation_errors(client, payload):
    path = "/predict/batch" if "documents" in payload else "/predict"
    assert client.post(path, json=payload).status_code == 422


@pytest.mark.parametrize("method", ["lime", "auto"])
def test_explain(client, clear_examples, method):
    r = client.post("/explain", json={"text": clear_examples["Business"], "method": method, "top_k": 5,
                                      "num_samples": 200})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["label"] == "Business" and len(b["top_words"]) == 5
    assert "<mark" in b["html"] and b["prediction"]["label"] == "Business"
    assert b["method"] in ("lime", "linear")


def test_explain_for_other_label(client, clear_examples):
    b = client.post("/explain", json={"text": clear_examples["Business"], "label": "Sports",
                                      "method": "lime", "num_samples": 100}).json()
    assert b["label"] == "Sports"


def test_feedback_flow(client, clear_examples):
    pred = client.post("/predict", json={"text": clear_examples["World"] + " mail me: a@b.com"}).json()
    r = client.post("/feedback", json={"request_id": pred["request_id"], "correct_label": "Business"})
    assert r.status_code == 200 and r.json()["feedback_id"] >= 1
    st = client.get("/feedback/stats").json()
    assert st["total"] >= 1 and st["correction_rate"] > 0
    from api.main import state
    df = state["feedback"].to_frame()
    assert not df["text"].str.contains("a@b.com").any()


def test_feedback_requires_text_or_request(client):
    assert client.post("/feedback", json={"correct_label": "World"}).status_code == 422
    assert client.post("/feedback", json={"correct_label": "Politics", "text": "x"}).status_code == 422
    r = client.post("/feedback", json={"correct_label": "World", "text": "Talks resumed in Geneva"})
    assert r.status_code == 200


def test_feedback_with_subtopic_and_plus_button(client, clear_examples):
    assert client.get("/feedback/subtopics").json()["subtopics"].keys() == {"World", "Sports", "Business", "Sci/Tech"}
    r = client.post("/feedback/subtopics", json={"label": "Sports", "name": "Football"})
    assert r.status_code == 200 and r.json() == {"label": "Sports", "name": "Football", "created": True}
    assert client.post("/feedback/subtopics", json={"label": "Sports", "name": "football"}).json()["created"] is False
    listed = client.get("/feedback/subtopics", params={"label": "Sports"}).json()
    assert listed == {"subtopics": {"Sports": ["Football"]}}
    assert client.get("/feedback/subtopics", params={"label": "Politics"}).status_code == 422
    assert client.post("/feedback/subtopics", json={"label": "Politics", "name": "x"}).status_code == 422

    pred = client.post("/predict", json={"text": clear_examples["Sports"]}).json()
    r = client.post("/feedback", json={"request_id": pred["request_id"], "correct_label": "Sports",
                                       "sub_label": "FOOTBALL"})
    assert r.status_code == 200 and r.json()["sub_label"] == "Football"
    r = client.post("/feedback", json={"text": "Rate cut", "correct_label": "Business", "sub_label": "Central banks"})
    assert r.json()["sub_label"] == "Central banks"
    assert "Central banks" in client.get("/feedback/subtopics").json()["subtopics"]["Business"]
    assert client.get("/feedback/stats").json()["by_sub_label"]["Sports"]["Football"] >= 1
    too_long = {"text": "x", "correct_label": "World", "sub_label": "y" * 61}
    assert client.post("/feedback", json=too_long).status_code == 422


def test_drift_endpoint_and_metrics(client, test_df):
    docs = [{"text": t} for t in test_df["text"].head(150)]
    client.post("/predict/batch", json={"documents": docs})
    d = client.get("/drift").json()
    assert d["window_size"] >= 100
    assert {"vocab_js", "length_psi", "label_psi", "confidence_psi", "oov_rate"} <= set(d["metrics"])
    assert isinstance(d["drift_detected"], bool) and "vocab_js" in d["thresholds"]
    text = client.get("/metrics").text
    for name in ("docclass_api_requests_total", "docclass_predictions_total", "docclass_ood_total",
                 "docclass_prediction_confidence_bucket", "docclass_text_drift", "docclass_model_info",
                 "docclass_feedback_total", "docclass_model_inference_seconds_bucket",
                 "docclass_api_request_latency_seconds_bucket", "docclass_drift_detected"):
        assert name in text


def test_admin_reload_with_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    assert client.post("/admin/reload").status_code == 401
    r = client.post("/admin/reload", headers={"X-Admin-Token": "s3cret"})
    assert r.status_code == 200 and r.json()["status"] == "reloaded"
    from api.main import RuntimeBundle, state
    assert isinstance(state.get("bundle"), RuntimeBundle)


def test_feedback_human_in_the_loop_verify_and_drift_pii_masking(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    r = client.post("/feedback", json={"correct_label": "Sports", "text": "Match result, mail coach@club.org",
                                       "verified": False})
    assert r.status_code == 200 and r.json()["verified"] is False
    fid = r.json()["feedback_id"]
    assert client.get("/feedback/stats").json()["unverified"] >= 1
    vr = client.post("/admin/feedback/verify", json={"feedback_ids": [fid], "reviewer_id": "editor-1"},
                     headers={"X-Admin-Token": "s3cret"})
    assert vr.status_code == 200 and vr.json()["updated"] >= 1

    # PII không được tồn tại thô trong bộ đệm RAM của DriftMonitor
    client.post("/predict", json={"text": "Stocks rallied today, contact cfo@bank.com for details"})
    from api.main import state
    buf_texts = [item[0] for item in state["bundle"].drift.buffer]
    assert not any("cfo@bank.com" in t for t in buf_texts)


def test_admin_locked_without_token(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert client.post("/admin/reload").status_code == 403
    assert client.post("/admin/feedback/verify", json={"feedback_ids": [1]}).status_code == 403


def test_review_queue_lists_approves_and_rejects(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert client.get("/admin/feedback").status_code == 403
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    monkeypatch.delenv("FEEDBACK_DEFAULT_VERIFIED", raising=False)
    assert client.get("/admin/feedback").status_code == 401
    admin = {"X-Admin-Token": "s3cret"}

    def pending() -> dict:
        body = client.get("/admin/feedback", headers=admin).json()
        assert body["total"] == len(body["items"])
        return {i["id"]: i for i in body["items"]}

    ok, bad = (client.post("/feedback", json={"text": t, "correct_label": "World", "predicted_label": "Sports"})
               .json()["feedback_id"] for t in ("Review me, mail boss@corp.com", "Spam spam"))
    assert list(pending())[:2] == [bad, ok]  # mới nhất đứng trước
    item = pending()[ok]
    assert (item["predicted_label"], item["correct_label"]) == ("Sports", "World")
    assert "boss@corp.com" not in item["text"]

    unused = client.get("/feedback/stats").json()["unused"]
    client.post("/admin/feedback/verify", json={"feedback_ids": [ok]}, headers=admin)
    assert client.post("/admin/feedback/reject", json={"feedback_ids": [bad]}).status_code == 401
    r = client.post("/admin/feedback/reject", json={"feedback_ids": [bad], "reviewer_id": "editor-1"}, headers=admin)
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    assert not {ok, bad} & set(pending())
    assert client.get("/feedback/stats").json()["unused"] == unused + 1  # bài bị loại không vào hàng chờ retrain


def test_review_page_has_no_feedback_content(client):
    page = client.get("/review")
    assert page.status_code == 200 and "Duyệt feedback" in page.text
    assert "Spam spam" not in page.text  # nội dung chỉ tải qua API có token


def test_only_admin_can_mark_feedback_verified(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    monkeypatch.delenv("FEEDBACK_DEFAULT_VERIFIED", raising=False)
    body = {"correct_label": "Sports", "text": "Late goal wins the derby", "verified": True}
    assert client.post("/feedback", json=body).json()["verified"] is False
    assert client.post("/feedback", json=body, headers={"X-Admin-Token": "wrong"}).json()["verified"] is False
    assert client.post("/feedback", json=body, headers={"X-Admin-Token": "s3cret"}).json()["verified"] is True


def test_demo_and_review_pages_link_to_each_other(client):
    for page in ("/demo", "/review"):
        nav = client.get(page).text.split("<nav", 1)[1].split("</nav>", 1)[0]
        assert 'href="/demo"' in nav and 'href="/review"' in nav


def test_docs_and_demo(client):
    assert client.get("/openapi.json").status_code == 200
    assert "AG News" in client.get("/demo").text
