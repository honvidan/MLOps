"""FastAPI service phân loại & định tuyến văn bản. Swagger: /docs, ReDoc: /redoc, demo: /demo."""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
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
    Prediction,
)
from docclass import config
from docclass.drift import load_reference
from docclass.feedback import FeedbackStore
from docclass.model_io import read_champion
from docclass.predictor import Predictor
from docclass.text import mask_pii, tokenize

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("docclass-api")

state: dict = {}
_reload_lock = threading.Lock()
CACHE_SIZE = int(os.getenv("PREDICTION_CACHE_SIZE", 10_000))


def load_artifacts() -> None:
    predictor = Predictor.load()
    meta = predictor.metadata
    MODEL_INFO.clear()
    MODEL_INFO.labels(str(meta.get("model_name")), str(meta.get("version"))).set(1)
    OOD_THRESHOLD.set(predictor.ood.threshold)
    state["predictor"] = predictor
    ref = config.MODELS_DIR / predictor.name / "reference_stats.json"
    state["drift"] = DriftMonitor(load_reference(ref if ref.exists() else config.MODELS_DIR / "reference_stats.json"),
                                  window=int(os.getenv("DRIFT_WINDOW", 500)),
                                  every=int(os.getenv("DRIFT_EVERY", 50)))
    state.setdefault("cache", OrderedDict())
    state.setdefault("feedback", FeedbackStore(config.FEEDBACK_DB))


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    state.clear()


app = FastAPI(
    title="AG News Classification API",
    description=("Phân loại tin tức theo 4 chủ đề AG News (World, Sports, Business, Sci/Tech) bằng DistilBERT "
                 "(champion) hoặc TF-IDF + LogReg (baseline). Phát hiện văn bản ngoài miền (trả `unknown`, "
                 "chuyển human-review), giải thích bằng LIME, thu nhãn sửa để retrain tự động."),
    version="1.0.0",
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


def require_admin(x_admin_token: str | None = Header(None)) -> None:
    token = os.getenv("ADMIN_TOKEN")
    if token and x_admin_token != token:
        raise HTTPException(status_code=401, detail="Sai hoặc thiếu X-Admin-Token")


def _remember(request_id: str, text: str, pred: dict) -> None:
    cache: OrderedDict = state["cache"]
    cache[request_id] = {"text": mask_pii(text), "predicted_label": pred["label"],
                         "confidence": pred["confidence"]}
    while len(cache) > CACHE_SIZE:
        cache.popitem(last=False)


def _predict(docs: list[Document]) -> list[Prediction]:
    predictor: Predictor = state["predictor"]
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
    state["drift"].add(texts, [r["predicted_class"] for r in results], [r["confidence"] for r in results],
                       [r["oov_ratio"] for r in results])
    return out


@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok", "model_loaded": "predictor" in state}


@app.get("/model/info", response_model=ModelInfo, tags=["ops"])
def model_info():
    p: Predictor = state["predictor"]
    m = p.metadata
    champ = read_champion() or {}
    return ModelInfo(model_name=m.get("model_name"), version=str(m.get("version")), ood_threshold=p.ood.threshold,
                     labels=p.classes, routing=config.ROUTING, metrics=m.get("metrics", {}),
                     trained_at=m.get("trained_at"), champion=champ.get("champion"),
                     challenger=champ.get("challenger"), registered_model=config.REGISTERED_MODEL_NAME)


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(doc: Document):
    """Phân loại 1 văn bản và trả về bộ phận cần chuyển đến."""
    return _predict([doc])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(req: BatchRequest):
    return BatchResponse(predictions=_predict(req.documents),
                         model_version=str(state["predictor"].metadata.get("version")))


@app.post("/explain", response_model=Explanation, tags=["explainability"])
def explain(req: ExplainRequest):
    """Các từ quyết định nhãn (LIME, hoặc đóng góp chính xác nếu model tuyến tính) + HTML tô màu."""
    pred = _predict([req])[0]
    try:
        exp = state["predictor"].explain(req.text, label=req.label, method=req.method, top_k=req.top_k,
                                         num_samples=req.num_samples)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Explanation(prediction=pred, **exp)


@app.post("/feedback", response_model=FeedbackResponse, tags=["continuous learning"])
def feedback(req: FeedbackRequest):
    """Ghi nhận nhãn đúng do người xử lý sửa. Văn bản được che PII trước khi lưu."""
    cached = state["cache"].get(req.request_id) if req.request_id else None
    text = req.text or (cached or {}).get("text")
    if not text:
        raise HTTPException(status_code=422, detail="Cần `text` hoặc `request_id` còn hiệu lực")
    predicted = req.predicted_label or (cached or {}).get("predicted_label")
    store: FeedbackStore = state["feedback"]
    fid = store.add(text, req.correct_label, predicted_label=predicted,
                    confidence=(cached or {}).get("confidence"), request_id=req.request_id,
                    model_version=str(state["predictor"].metadata.get("version")))
    FEEDBACK.labels(kind="corrected" if predicted and predicted != req.correct_label else "confirmed").inc()
    return FeedbackResponse(feedback_id=fid, total_unused=store.stats()["unused"])


@app.get("/feedback/stats", tags=["continuous learning"])
def feedback_stats():
    return state["feedback"].stats()


@app.get("/drift", tags=["ops"])
def drift():
    """Chỉ số drift văn bản hiện tại trên cửa sổ request gần nhất."""
    d: DriftMonitor = state["drift"]
    over = d.drifted()
    return {"window_size": len(d.buffer), "metrics": d.latest, "thresholds": d.thresholds,
            "drift_detected": bool(over), "drifted_metrics": over}


@app.post("/admin/reload", tags=["ops"], dependencies=[Depends(require_admin)])
def reload_model():
    """Nạp lại model sau khi retrain (không cần restart container)."""
    with _reload_lock:
        load_artifacts()
    RELOADS.inc()
    m = state["predictor"].metadata
    return {"status": "reloaded", "model_name": m.get("model_name"), "version": m.get("version")}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
def demo():
    return (Path(__file__).parent / "static" / "demo.html").read_text(encoding="utf-8")
