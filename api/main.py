"""FastAPI service phân loại & định tuyến văn bản. Swagger: /docs, ReDoc: /redoc, demo: /demo."""
from __future__ import annotations

import asyncio
import gc
import logging
import os
import secrets
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.monitoring import (
    CONFIDENCE,
    DOC_LENGTH,
    FEEDBACK,
    INFERENCE,
    LATENCY,
    MODEL_INFO,
    OOD,
    OOD_THRESHOLD,
    PREDICTIONS,
    RELOADS,
    REQUESTS,
    DriftMonitor,
)
from api.schemas import (
    BatchRequest,
    BatchResponse,
    Document,
    ExplainRequest,
    Explanation,
    FeedbackRequest,
    FeedbackResponse,
    ModelInfo,
    PendingFeedbackList,
    Prediction,
    SearchRequest,
    SearchResponse,
    SubtopicCreate,
    SubtopicCreated,
    SubtopicList,
    TopicAssignment,
    TopicAssignRequest,
    TopicExamples,
    TopicList,
    TopicTree,
    VerifyFeedbackRequest,
)
from docclass import config
from docclass.feedback import FeedbackStore
from docclass.model_io import read_champion
from docclass.predictor import Predictor
from docclass.text import mask_pii, tokenize

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("docclass-api")


@dataclass(frozen=True)
class RuntimeBundle:
    """Gói trạng thái bất biến theo phiên bản model: đảm bảo hoán đổi nguyên tử (atomic pointer swap)
    khi gọi `/admin/reload`, tránh Race Condition giữa `predictor` và `DriftMonitor`."""
    predictor: Predictor
    drift: DriftMonitor


state: dict = {}
_reload_lock = threading.Lock()
_search_lock = threading.Lock()
_async_reload_lock = asyncio.Lock()
CACHE_SIZE = int(os.getenv("PREDICTION_CACHE_SIZE", 10_000))


def _release_unused_memory() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def build_runtime_bundle() -> RuntimeBundle:
    """Nạp toàn bộ model mới & mốc drift ở biến cục bộ trước khi chạm vào `state` đang phục vụ."""
    predictor = Predictor.load()
    drift_mon = DriftMonitor(
        predictor.reference_stats,
        window=int(os.getenv("DRIFT_WINDOW", 500)),
        every=int(os.getenv("DRIFT_EVERY", 50)),
    )
    return RuntimeBundle(predictor=predictor, drift=drift_mon)


def load_artifacts() -> RuntimeBundle:
    new_bundle = build_runtime_bundle()
    old_bundle = state.get("bundle")
    # Atomic swap: mọi request đọc `state["bundle"]` luôn thấy cặp (predictor, drift) đồng nhất
    state["bundle"] = new_bundle
    state["predictor"] = new_bundle.predictor
    state["drift"] = new_bundle.drift
    state.setdefault("cache", OrderedDict())
    state.setdefault("feedback", FeedbackStore(config.FEEDBACK_DB))
    meta = new_bundle.predictor.metadata
    MODEL_INFO.clear()
    MODEL_INFO.labels(str(meta.get("model_name")), str(meta.get("version"))).set(1)
    OOD_THRESHOLD.set(new_bundle.predictor.ood.threshold)
    if old_bundle is not None:
        del old_bundle
        _release_unused_memory()
    return new_bundle


def _get_bundle() -> RuntimeBundle:
    bundle: RuntimeBundle | None = state.get("bundle")
    if bundle is not None:
        return bundle
    if "predictor" in state and "drift" in state:
        return RuntimeBundle(predictor=state["predictor"], drift=state["drift"])
    raise HTTPException(status_code=503, detail="Model chưa sẵn sàng")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    state.clear()
    _release_unused_memory()


app = FastAPI(
    title="AG News Classification API",
    description=("Phân loại tin tức theo 4 chủ đề AG News (World, Sports, Business, Sci/Tech) bằng model "
                 "Transformer (champion) hoặc TF-IDF + LogReg (baseline). Phát hiện văn bản ngoài miền (trả `unknown`, "
                 "chuyển human-review), giải thích bằng LIME, thu nhãn sửa có kiểm duyệt (kèm chủ đề con tuỳ chọn) để "
                 "retrain tự động, và tìm bài gần nghĩa trong dữ liệu (semantic search)."),
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    path = request.url.path
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        if path != "/metrics":
            LATENCY.labels(endpoint=path).observe(time.perf_counter() - start)
            REQUESTS.labels(endpoint=path, status=str(status)).inc()


def _is_admin(x_admin_token: str | None) -> bool:
    token = os.getenv("ADMIN_TOKEN")
    return bool(token and x_admin_token) and secrets.compare_digest(x_admin_token.encode(), token.encode())


def require_admin(x_admin_token: str | None = Header(None)) -> None:
    if not os.getenv("ADMIN_TOKEN"):
        raise HTTPException(status_code=403, detail="Endpoint quản trị đang khoá: chưa đặt ADMIN_TOKEN")
    if not _is_admin(x_admin_token):
        raise HTTPException(status_code=401, detail="Sai hoặc thiếu X-Admin-Token")


def _remember(request_id: str, text: str, pred: dict) -> None:
    cache: OrderedDict = state["cache"]
    cache[request_id] = {"text": mask_pii(text), "predicted_label": pred["label"],
                         "confidence": pred["confidence"]}
    while len(cache) > CACHE_SIZE:
        cache.popitem(last=False)


def _predict(docs: list[Document], bundle: RuntimeBundle | None = None) -> list[Prediction]:
    snap = bundle or _get_bundle()
    predictor = snap.predictor
    texts = [d.text for d in docs]
    results = predictor.predict(texts)
    INFERENCE.labels(model_name=predictor.name, batch="1" if len(texts) == 1 else "n").observe(
        predictor.last_inference_s)
    version = str(predictor.metadata.get("version"))
    out = []
    for d, r in zip(docs, results):
        rid = uuid.uuid4().hex
        PREDICTIONS.labels(label=r["label"]).inc()
        CONFIDENCE.observe(r["confidence"])
        DOC_LENGTH.observe(len(tokenize(d.text)))
        if r["is_out_of_domain"]:
            OOD.labels(reason=r["ood_reason"]).inc()
        _remember(rid, d.text, r)
        out.append(Prediction(request_id=rid, doc_id=d.doc_id, model_version=version, **r))
    snap.drift.add(texts, [r["predicted_class"] for r in results], [r["confidence"] for r in results],
                   [r["oov_ratio"] for r in results])
    return out


@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok", "model_loaded": "bundle" in state or "predictor" in state}


@app.get("/model/info", response_model=ModelInfo, tags=["ops"])
def model_info():
    p = _get_bundle().predictor
    m = p.metadata
    champ = read_champion() or {}
    return ModelInfo(model_name=m.get("model_name"), version=str(m.get("version")),
                     base_checkpoint=m.get("base_checkpoint"), ood_threshold=p.ood.threshold,
                     labels=p.classes, routing=config.ROUTING, metrics=m.get("metrics", {}),
                     trained_at=m.get("trained_at"), champion=champ.get("champion"),
                     challenger=champ.get("challenger"), registered_model=config.REGISTERED_MODEL_NAME)


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(doc: Document):
    """Phân loại 1 văn bản và trả về bộ phận cần chuyển đến."""
    return _predict([doc])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(req: BatchRequest):
    snap = _get_bundle()
    return BatchResponse(predictions=_predict(req.documents, bundle=snap),
                         model_version=str(snap.predictor.metadata.get("version")))


@app.post("/explain", response_model=Explanation, tags=["explainability"])
def explain(req: ExplainRequest):
    """Các từ quyết định nhãn (LIME, hoặc đóng góp chính xác nếu model tuyến tính) + HTML tô màu."""
    snap = _get_bundle()
    pred = _predict([req], bundle=snap)[0]
    try:
        exp = snap.predictor.explain(req.text, label=req.label, method=req.method, top_k=req.top_k,
                                     num_samples=req.num_samples)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Explanation(prediction=pred, **exp)


@app.post("/feedback", response_model=FeedbackResponse, tags=["continuous learning"])
def feedback(req: FeedbackRequest, x_admin_token: str | None = Header(None)):
    """Ghi nhận nhãn đúng do người xử lý sửa. Văn bản được che PII trước khi lưu.

    Mặc định chờ duyệt; `verified=true` chỉ có tác dụng khi kèm `X-Admin-Token` đúng."""
    snap = _get_bundle()
    cached = state["cache"].get(req.request_id) if req.request_id else None
    text = req.text or (cached or {}).get("text")
    if not text:
        raise HTTPException(status_code=422, detail="Cần `text` hoặc `request_id` còn hiệu lực")
    predicted = req.predicted_label or (cached or {}).get("predicted_label")
    default_verified = os.getenv("FEEDBACK_DEFAULT_VERIFIED", "0") == "1"
    is_verified = req.verified is not False and (default_verified or (bool(req.verified) and _is_admin(x_admin_token)))
    store: FeedbackStore = state["feedback"]
    try:
        fid = store.add(text, req.correct_label, predicted_label=predicted,
                        confidence=(cached or {}).get("confidence"), request_id=req.request_id,
                        model_version=str(snap.predictor.metadata.get("version")),
                        verified=is_verified, reviewer_id=req.reviewer_id, sub_label=req.sub_label)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    FEEDBACK.labels(kind="corrected" if predicted and predicted != req.correct_label else "confirmed").inc()
    return FeedbackResponse(feedback_id=fid, verified=is_verified, sub_label=store.get(fid).get("sub_label"),
                            total_unused=store.stats()["unused"])


@app.get("/feedback/subtopics", response_model=SubtopicList, tags=["continuous learning"])
def list_subtopics(label: str | None = None):
    """Danh sách chủ đề con đã lưu trong feedback (lọc theo một nhãn chính nếu truyền `label`)."""
    if label is not None and label not in config.LABELS:
        raise HTTPException(status_code=422, detail=f"label phải thuộc {config.LABELS}")
    return SubtopicList(subtopics=state["feedback"].list_subtopics(label))


@app.post("/feedback/subtopics", response_model=SubtopicCreated, tags=["continuous learning"])
def create_subtopic(req: SubtopicCreate):
    """Thêm chủ đề con mới dưới một nhãn chính. Chỉ để lưu nhãn, model vẫn phân loại 4 nhãn."""
    try:
        name, created = state["feedback"].add_subtopic(req.label, req.name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return SubtopicCreated(label=req.label, name=name, created=created)


@app.get("/admin/feedback", response_model=PendingFeedbackList, tags=["continuous learning"],
         dependencies=[Depends(require_admin)])
def pending_feedback(limit: int = Query(200, ge=1, le=1000)):
    """Feedback đang chờ duyệt, mới nhất đứng trước (trang `/review` dùng)."""
    total, items = state["feedback"].pending(limit)
    return PendingFeedbackList(total=total, items=items)


@app.post("/admin/feedback/reject", tags=["continuous learning"], dependencies=[Depends(require_admin)])
def reject_feedback(req: VerifyFeedbackRequest):
    """Loại feedback sai hoặc spam: cách ly, không xoá, không đưa vào retrain. Vẫn duyệt lại được qua `verify`."""
    state["feedback"].quarantine(req.feedback_ids, note=f"rejected by {req.reviewer_id}")
    return {"status": "rejected", "updated": len(req.feedback_ids)}


@app.post("/admin/feedback/verify", tags=["continuous learning"], dependencies=[Depends(require_admin)])
def verify_feedback(req: VerifyFeedbackRequest):
    """Duyệt danh sách feedback (human-in-the-loop gate) để đưa vào hàng đợi retrain."""
    store: FeedbackStore = state["feedback"]
    updated = store.verify(req.feedback_ids, reviewer_id=req.reviewer_id)
    return {"status": "verified", "updated": updated, "total_unused": store.stats()["unused"]}


@app.get("/feedback/stats", tags=["continuous learning"])
def feedback_stats():
    return state["feedback"].stats()


def _get_search_index():
    """Nạp chỉ mục semantic search lần đầu có người gọi `/search` (không làm chậm lúc khởi động API)."""
    idx = state.get("search")
    if idx is not None:
        return idx
    from docclass.search import SemanticIndex, index_dir

    with _search_lock:
        if state.get("search") is None:
            try:
                state["search"] = SemanticIndex.load(index_dir())
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
    return state["search"]


@app.post("/search", response_model=SearchResponse, tags=["semantic search"])
def search(req: SearchRequest):
    """Tìm các bài AG News trong dữ liệu của hệ thống gần nghĩa nhất với câu / từ khoá (cosine similarity).
    Độc lập với phân loại, không train lại model. Cần dựng chỉ mục trước bằng `make search-index`."""
    idx = _get_search_index()
    try:
        hits = idx.search(req.query, k=req.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return SearchResponse(query=req.query, encoder=str(idx.meta.get("encoder")), index_size=len(idx),
                          results=hits)


def _get_topics() -> dict[int, dict]:
    found = _get_search_index().topics
    if not found:
        raise HTTPException(status_code=503, detail="Chưa có cụm chủ đề. Chạy `make topics` rồi khởi động lại API.")
    return found


@app.get("/topics", response_model=TopicList, tags=["semantic search"])
def topics(label: str | None = None):
    """Các cụm chủ đề tự tìm bằng HDBSCAN trên kho bài, cụm nhiều bài đứng trước (lọc theo nhãn nếu truyền `label`)."""
    if label is not None and label not in config.LABELS:
        raise HTTPException(status_code=422, detail=f"label phải thuộc {config.LABELS}")
    items = [t for t in _get_topics().values() if label in (None, t["label"])]
    return TopicList(n_topics=len(items), topics=sorted(items, key=lambda t: -t["n_articles"]))


@app.get("/topics/tree", response_model=TopicTree, tags=["semantic search"])
def topics_tree():
    """Cây hai tầng: 4 nhãn AG News là chủ đề lớn, các cụm HDBSCAN là chủ đề con."""
    from docclass.topics import topic_tree

    found = _get_topics()
    return TopicTree(n_topics=len(found), groups=topic_tree(list(found.values())))


@app.post("/topics/assign", response_model=TopicAssignment, tags=["semantic search"])
def assign_topic(req: TopicAssignRequest):
    """Chủ đề con của một bài mới, theo cụm của các bài gần nghĩa nhất. Độc lập với model phân loại 4 nhãn."""
    _get_topics()
    try:
        found = _get_search_index().assign_topic(req.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return TopicAssignment(**(found or {}))


@app.get("/topics/{topic_id}/examples", response_model=TopicExamples, tags=["semantic search"])
def topic_examples(topic_id: int, k: int = Query(5, ge=1, le=10)):
    """Các bài tiêu biểu của một chủ đề con: gần tâm cụm nhất, bỏ bài trùng nội dung."""
    topic = _get_topics().get(topic_id)
    if topic is None:
        raise HTTPException(status_code=404, detail=f"Không có cụm {topic_id}")
    return TopicExamples(topic=topic, examples=_get_search_index().topic_examples(topic_id, k))


@app.get("/drift", tags=["ops"])
def drift():
    """Chỉ số drift văn bản hiện tại trên cửa sổ request gần nhất."""
    d = _get_bundle().drift
    over = d.drifted()
    return {"window_size": len(d.buffer), "metrics": d.latest, "thresholds": d.thresholds,
            "drift_detected": bool(over), "drifted_metrics": over}


@app.post("/admin/reload", tags=["ops"], dependencies=[Depends(require_admin)])
async def reload_model():
    """Nạp lại model ở thread nền và hoán đổi con trỏ nguyên tử (không chặn event loop, không race condition)."""
    def _sync_reload() -> RuntimeBundle:
        with _reload_lock:
            return load_artifacts()

    async with _async_reload_lock:
        bundle = await asyncio.to_thread(_sync_reload)
    RELOADS.inc()
    m = bundle.predictor.metadata
    return {"status": "reloaded", "model_name": m.get("model_name"), "version": m.get("version")}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
def demo():
    return (Path(__file__).parent / "static" / "demo.html").read_text(encoding="utf-8")


@app.get("/review", response_class=HTMLResponse, include_in_schema=False)
def review():
    """Trang duyệt feedback. Trang không chứa dữ liệu; danh sách chỉ tải được khi nhập đúng ADMIN_TOKEN."""
    return (Path(__file__).parent / "static" / "review.html").read_text(encoding="utf-8")
