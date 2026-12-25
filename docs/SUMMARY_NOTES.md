# Tổng hợp trao đổi: Hệ thống AG News Classification (MLOps)

> **Ghi chú cũ, chỉ để tham khảo.** Các số liệu và model ở đây (baseline v1, `colab-roberta-v1` chấm trên 300 mẫu) là của giai đoạn đầu, không phải hệ thống hiện tại. Số hiện tại: [README](../README.md) mục 6 và [reports/model_comparison.md](../reports/model_comparison.md).

Tài liệu này tóm tắt toàn bộ các nội dung đã kiểm tra, triển khai và giải thích trong phiên làm việc.

---

## 1. Web Application & Giao diện người dùng (UI)

Dự án đã tích hợp sẵn Web UI gọn nhẹ trực tiếp trong FastAPI (không tách rời frontend riêng):

* **Trang Demo người dùng (`/demo`)**: `api/static/demo.html`
  * Nhập văn bản hoặc chọn 4 mẫu thử (*Sports*, *Business*, *Science*, *Not news*).
  * **Find the topic**: Hiển thị chủ đề, chủ đề con, mức chắc chắn, nơi nên chuyển và thanh % của cả 4 chủ đề. Nhãn gốc và phiên bản model nằm ở *Technical details*.
  * **Show the words that mattered** (LIME): Tô màu trực quan các từ ủng hộ (xanh) / phản đối (đỏ) nhãn dự đoán.
  * **Is this result correct?**: Cho phép xác nhận hoặc chọn lại chủ đề đúng và gửi về hệ thống.
* **Tài liệu & thử nghiệm API**: `/docs` (Swagger UI) và `/redoc` (ReDoc).
* **Công cụ giám sát đi kèm**: MLflow UI (`:5000`), Grafana (`:3000`), Prometheus (`:9090`).

### Trạng thái đã khởi chạy trên máy local
* **Web App Demo**: `http://127.0.0.1:8000/demo`
* **Swagger UI**: `http://127.0.0.1:8000/docs`
* **MLflow UI**: `http://127.0.0.1:5000`
* **Model đang phục vụ**: `baseline v1` (`agnews-classifier@champion`) với kết quả:
  * **Test Accuracy**: `92.08%`
  * **Test Macro-F1**: `0.9206`
  * **OOD AUROC**: `0.950`
  * **Độ trễ p95 (CPU)**: `0.6 ms`

---

## 2. Khi nào hệ thống phân loại `unknown` (Ngoài miền / OOD)?

Khi một văn bản bị đánh dấu `unknown`, hệ thống bật `is_out_of_domain = true` và tự động điều hướng về hàng đợi `human-review`. Quá trình kiểm tra trong `OODDetector.decide()` (`src/docclass/ood.py`) thực hiện theo **3 điều kiện** (theo thứ tự ưu tiên):

1. **Văn bản quá ngắn hoặc rỗng (`ood_reason = "empty_text"`)**:
   * `len(clean_text(text)) < 3` ký tự (`MIN_TEXT_CHARS = 3`).
2. **Tỉ lệ từ lạ ngoài từ điển quá cao (`ood_reason = "high_oov_ratio"`)**:
   * `oov_ratio > 0.75` (trên 75% số từ unigram không có trong từ điển huấn luyện, `MAX_OOV_RATIO = 0.75`).
   * `baseline` dùng từ điển TF-IDF của nó; model Transformer dùng từ điển tin tức `news_vocab.txt` (từ có trong ít nhất 2 bài train).
3. **Độ tự tin thấp hơn ngưỡng OOD (`ood_reason = "low_confidence"`)**:
   * `max(predict_proba) < ood_threshold`.
   * Ngưỡng hiện tại của model `baseline v1` là **`0.5714` (`57.14%`)** (lưu trong `models/baseline/metadata.json`).
   * Ngưỡng này được hiệu chỉnh tự động trên tập `validation` để giữ lại đúng **95%** văn bản tin tức hợp lệ (`OOD_TARGET_COVERAGE = 0.95`).
   * Model Transformer với `ood_method: mahalanobis` (params.yaml) **thay** điều kiện này bằng `ood_reason = "far_from_topics"`: khoảng cách Mahalanobis từ vector của bài tới tâm chủ đề gần nhất quá xa. Ngưỡng vẫn lấy từ validation để giữ 95% tin. Lưu ý: tin nằm giữa hai chủ đề (xác suất thấp nhưng vẫn là tin tức) không còn bị chuyển người duyệt chỉ vì xác suất thấp.

---

## 3. Khi gửi Feedback, hệ thống cập nhật ở đâu?

Khi gửi **góp ý** (`POST /feedback` trong `api/main.py`), dữ liệu được cập nhật ở **2 nơi ngay lập tức**:

1. **Cơ sở dữ liệu SQLite (`data/feedback/feedback.db`)**:
   * Lưu vào bảng `feedback` (`src/docclass/feedback.py`).
   * Văn bản được che thông tin cá nhân (`mask_pii`: ẩn email, số điện thoại, URL, số thẻ) trước khi lưu.
   * Ghi nhận `correct_label`, `predicted_label`, `confidence`, `request_id`, `model_version`, `verified = 1`, `used_in_training = 0`.
2. **Chỉ số giám sát Prometheus (`/metrics`)**:
   * Tăng bộ đếm `docclass_feedback_total{kind="corrected"}` (nếu sửa khác nhãn dự đoán) hoặc `kind="confirmed"` (nếu trùng nhãn dự đoán).
   * Nếu tỉ lệ sửa nhãn vượt ngưỡng, Alertmanager sẽ kích hoạt cảnh báo `HighCorrectionRate`.

> **Lưu ý**: Gửi feedback **không** thay đổi model ngay lập tức. Khi đủ số lượng feedback chưa dùng (`min_feedback = 50`, hoặc `10` nếu có drift), `scheduler` (hoặc `python -m docclass.retrain`) sẽ train model challenger mới, chỉ *promote* nếu không kém hơn champion hiện tại, đánh dấu `used_in_training = 1` và tự nạp lại model qua `/admin/reload`.

---

## 4. Trích xuất đặc trưng (Feature Extraction)

Dự án thực hiện trích xuất đặc trưng ở **2 mô hình** và **1 bước tiền xử lý**:

### a) Model Baseline (`src/docclass/models.py` — đang chạy)
* Văn bản qua `clean_text()` (`src/docclass/text.py`): bỏ HTML, giải mã ký tự lỗi AG News, che PII, chuyển chữ thường.
* **`TfidfVectorizer`** trích xuất:
  * **Unigram & Bigram (1–2 từ liên tiếp)**: `ngram_range=(1, 2)`.
  * **Trọng số TF-IDF làm mượt logarit**: `sublinear_tf=True`.
  * **Lọc từ điển**: bỏ từ quá hiếm (`min_df=2`), bỏ từ quá phổ biến (`max_df=0.9`), giới hạn tối đa **`300.000` đặc trưng** (`max_features=300_000`).

### b) Model chính DistilBERT (`src/docclass/transformer.py`)
* **`AutoTokenizer` (`distilbert-base-uncased`)** trích xuất **WordPiece subword tokens** (`input_ids`, `attention_mask`).
* Độ dài tối đa `max_length=256` tokens với chiến lược **Head + Tail truncation** (giữ phần đầu và cuối văn bản nếu dài quá 256 tokens).

### c) Đặc trưng phụ cho DataOps, OOD & Drift
* **DataOps (`src/docclass/data.py`)**: trích xuất `source` (hãng tin: Reuters, AP, AFP, Yahoo/Other wire) và `n_chars` (độ dài ký tự).
* **OOD & Drift (`src/docclass/ood.py`, `src/docclass/drift.py`)**: trích xuất `oov_ratio` (tỉ lệ từ ngoài từ điển), độ dài văn bản (số từ), phân phối từ vựng, nhãn dự đoán và độ tự tin.

---

## 5. Fine-tune, Embedding & Các chỉnh sửa trong phiên

### a) Cách thức Fine-tune (`src/docclass/transformer.py`)
* **Mô hình**: Fine-tune `distilbert-base-uncased` (`AutoModelForSequenceClassification`, 4 nhãn đầu ra), che PII (`mask_pii`) trước khi tokenize, cắt văn bản theo chiến lược **Head + Tail truncation** (`max_length=256`).
* **Tối ưu hóa**: `AdamW` (`lr=5e-5`, `weight_decay=0.01`), `get_linear_schedule_with_warmup` (`warmup_ratio=0.1`), `clip_grad_norm_(1.0)`, hỗ trợ **FP16 (AMP)** trên GPU CUDA.
* **Chọn checkpoint & Hiệu chỉnh**: Nếu `epochs > 1`, giữ lại `best_state` có `val_loss` thấp nhất; sau khi train xong, hiệu chỉnh xác suất bằng **Temperature Scaling** trên tập validation.
* **Continuous Training (`src/docclass/retrain.py`)**: Hỗ trợ fine-tune tiếp (`incremental`) từ champion hiện tại với `lr=2e-5` kết hợp replay dữ liệu cũ và feedback mới.

### b) Sử dụng Embedding
* **Model Baseline (đang chạy: TF-IDF + Logistic Regression)**: **Không** dùng embedding; biểu diễn văn bản bằng vector thưa **TF-IDF** (1–2 gram).
* **Model chính (DistilBERT)**: **Có** dùng embedding — chuyển WordPiece token thành **token embeddings + positional embeddings**, sau đó qua 6 tầng Transformer encoder tạo **contextual embeddings** trước khi phân loại.

### c) Các chỉnh sửa thực tế trong phiên làm việc
Không sửa logic fine-tune DistilBERT; chỉ sửa 2 điểm để tương thích Windows:
1. `src/docclass/train_baseline.py`: Đổi `NamedTemporaryFile` sang `TemporaryDirectory` để tránh lỗi `PermissionError` khi `joblib.dump` trên Windows.
2. `src/docclass/model_io.py`: Thêm `encoding="utf-8"` khi đọc/ghi `metadata.json` và `champion.json`.

---

## 6. Nâng cấp lên Model RoBERTa từ Colab A100 (So sánh sự khác biệt)

Đã tải checkpoint `results_roberta/checkpoint-600` (`roberta-base` fine-tuned) từ Google Colab A100 về `models/distilbert/`, cài đặt `torch` (CPU) + `transformers`, hiệu chỉnh ngưỡng OOD và chuyển `@champion` sang **`colab-roberta-v1`**.

### Bảng so sánh trước và sau khi áp dụng model từ Colab

| Tiêu chí | Trước (`baseline v1`) | Sau (`colab-roberta-v1`) |
|---|---|---|
| **Kiến trúc model** | TF-IDF (1–2 gram) + Logistic Regression | **RoBERTa-base** (`RobertaForSequenceClassification`) |
| **Biểu diễn đặc trưng** | Vector thưa TF-IDF (tối đa 300.000 features), **không** dùng embedding | **WordPiece/BPE + Contextual Embeddings** (Transformer) |
| **Nơi huấn luyện** | CPU local (21 giây) | Google Colab **GPU A100** |
| **Test Accuracy** | `92.08%` | **`93.33%`** *(đo trên 300 mẫu test)* |
| **Test Macro-F1** | `0.9206` | **`0.9334`** *(đo trên 300 mẫu test)* |
| **Ngưỡng OOD (`unknown`)** | `0.5714` (`57.14%`) + kiểm tra `oov_ratio > 0.75` | **`0.7964` (`79.64%`)** *(dựa trên confidence & độ dài)* |
| **Thư viện phục vụ** | `scikit-learn` | `torch` (CPU) + `transformers` |
