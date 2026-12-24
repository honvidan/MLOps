"""Pydantic schema cho request/response (hiển thị trên Swagger /docs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from docclass import config

LabelName = Literal["World", "Sports", "Business", "Sci/Tech"]


class Document(BaseModel):
    text: str = Field(..., min_length=1, max_length=config.MAX_TEXT_CHARS,
                      description="Nội dung văn bản / email (tiêu đề + thân)")
    doc_id: str | None = Field(None, description="ID tuỳ chọn của văn bản phía client")

    model_config = {"json_schema_extra": {"examples": [{
        "doc_id": "email-001",
        "text": "Apple shares jumped 6% after the company reported record iPhone sales in the holiday quarter.",
    }]}}


class LabelProb(BaseModel):
    label: str
    probability: float


class Prediction(BaseModel):
    request_id: str = Field(..., description="Dùng request_id này khi gửi /feedback")
    doc_id: str | None = None
    label: str = Field(..., description="Nhãn cuối cùng; 'unknown' nếu văn bản ngoài miền")
    predicted_class: str = Field(..., description="Lớp có xác suất cao nhất (kể cả khi OOD)")
    confidence: float
    route_to: str = Field(..., description="Bộ phận/hàng đợi nhận văn bản")
    is_out_of_domain: bool
    ood_reason: str | None = None
    oov_ratio: float
    top_k: list[LabelProb]
    model_version: str


class BatchRequest(BaseModel):
    documents: list[Document] = Field(..., min_length=1, max_length=256)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    model_version: str


class ExplainRequest(Document):
    label: LabelName | None = Field(None, description="Giải thích cho nhãn này (mặc định: nhãn dự đoán)")
    method: Literal["auto", "lime", "linear"] = "auto"
    top_k: int = Field(10, ge=1, le=30)
    num_samples: int = Field(500, ge=50, le=3000, description="Số mẫu nhiễu cho LIME")


class WordWeight(BaseModel):
    word: str
    weight: float


class Explanation(BaseModel):
    label: str
    probability: float
    method: str
    top_words: list[WordWeight]
    html: str = Field(..., description="Văn bản đã tô màu: xanh ủng hộ nhãn, đỏ chống lại")
    prediction: Prediction


class FeedbackRequest(BaseModel):
    correct_label: LabelName
    request_id: str | None = Field(None, description="request_id từ /predict (khuyến nghị)")
    text: str | None = Field(None, max_length=config.MAX_TEXT_CHARS,
                             description="Bắt buộc nếu không có request_id hoặc request_id đã hết hạn")
    predicted_label: str | None = None
    reviewer_id: str | None = Field(None, description="Định danh người duyệt nhãn (human-in-the-loop)")
    verified: bool | None = Field(None, description="Mặc định chờ duyệt; `true` cần header X-Admin-Token")
    sub_label: str | None = Field(None, max_length=60,
                                  description="Chủ đề con tuỳ chọn thuộc `correct_label` (ví dụ Sports → Football). "
                                              "Chỉ được lưu lại, model vẫn học 4 nhãn")


class SubtopicCreate(BaseModel):
    label: LabelName = Field(..., description="Một trong 4 nhãn chính")
    name: str = Field(..., min_length=1, max_length=60, description="Tên chủ đề con mới")


class SubtopicCreated(BaseModel):
    label: str
    name: str = Field(..., description="Tên đã lưu (trùng tên cũ, không phân biệt hoa thường, thì giữ tên cũ)")
    created: bool


class SubtopicList(BaseModel):
    subtopics: dict[str, list[str]] = Field(..., description="{nhãn chính: [chủ đề con, ...]}")


class VerifyFeedbackRequest(BaseModel):
    feedback_ids: list[int] = Field(..., min_length=1, description="Danh sách ID feedback cần duyệt cho phép retrain")
    reviewer_id: str = Field("admin", min_length=1)


class PendingFeedback(BaseModel):
    id: int
    created_at: str
    text: str = Field(..., description="Nội dung đã che PII")
    predicted_label: str | None = None
    correct_label: str


class PendingFeedbackList(BaseModel):
    total: int
    items: list[PendingFeedback]


class FeedbackResponse(BaseModel):
    feedback_id: int
    stored_text_masked: bool = True
    verified: bool = True
    sub_label: str | None = None
    total_unused: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="Một câu hoặc vài từ khoá")
    k: int = Field(5, ge=1, le=10, description="Số bài gần nhất cần trả về (gợi ý 3 đến 5)")

    model_config = {"json_schema_extra": {"examples": [{"query": "war bomb Iran kill people", "k": 5}]}}


class SearchHit(BaseModel):
    rank: int
    score: float = Field(..., description="Cosine similarity giữa câu tìm và bài (càng gần 1 càng giống)")
    article_id: str
    title: str
    text: str
    label: str = Field(..., description="Chủ đề gốc của bài trong AG News")
    topic: str | None = Field(None, description="Tên cụm chủ đề (HDBSCAN, từ khoá do máy ghép); null nếu bài không "
                                                "thuộc cụm nào hoặc chưa chạy `make topics`")
    topic_label: str | None = Field(None, description="Chủ đề lớn của cụm; có thể khác `label` của riêng bài này")


class SearchResponse(BaseModel):
    query: str
    encoder: str = Field(..., description="Encoder đã dùng để dựng chỉ mục (minilm hoặc tfidf)")
    index_size: int
    results: list[SearchHit]


class Topic(BaseModel):
    id: int
    name: str = Field(..., description="3 từ khoá đặc trưng nhất của cụm")
    keywords: list[str]
    label: str = Field(..., description="Nhãn AG News chiếm nhiều nhất trong cụm")
    label_share: float
    n_articles: int


class TopicList(BaseModel):
    n_topics: int
    topics: list[Topic]


class SubTopic(Topic):
    mixed: bool = Field(..., description="Cụm lẫn nhãn: nhãn chính chiếm dưới 70% số bài")


class TopicGroup(BaseModel):
    label: str = Field(..., description="Chủ đề lớn: một trong 4 nhãn AG News")
    n_topics: int
    n_articles: int
    topics: list[SubTopic]


class TopicTree(BaseModel):
    n_topics: int
    groups: list[TopicGroup]


class TopicAssignRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=config.MAX_TEXT_CHARS, description="Bài cần tìm chủ đề con")


class TopicAssignment(BaseModel):
    topic: Topic | None = Field(None, description="Chủ đề con; null nếu các bài gần nhất không cùng một cụm")
    support: float | None = Field(None, description="Tỉ lệ bài trong 15 bài gần nhất thuộc cụm này")


class TopicExample(BaseModel):
    article_id: str
    title: str
    text: str
    label: str = Field(..., description="Nhãn gốc của bài trong AG News")


class TopicExamples(BaseModel):
    topic: Topic
    examples: list[TopicExample]


class ModelInfo(BaseModel):
    model_name: str | None
    version: str | None
    base_checkpoint: str | None = Field(None, description="Checkpoint gốc của model Transformer, vd. roberta-base")
    ood_threshold: float
    labels: list[str]
    routing: dict[str, str]
    metrics: dict
    trained_at: str | None = None
    champion: str | None = Field(None, description="Model đang được chọn làm champion")
    challenger: str | None = None
    registered_model: str | None = None
