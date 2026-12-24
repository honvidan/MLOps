# ARCHITECTURE

## 1. Tổng quan

Hệ thống nhận tin tức (tiêu đề + đoạn mô tả), gán 1 trong 4 chủ đề AG News bằng một model phẳng, hoặc trả `unknown` và đẩy sang hàng đợi người xử lý khi văn bản nằm ngoài miền. Nhãn người xử lý sửa được thu lại; scheduler theo dõi drift và feedback để retrain tự động, model mới chỉ thay model cũ khi không kém hơn.

```mermaid
flowchart LR
  subgraph DataOps["DataOps (DVC)"]
    A[download] --> B[prepare<br/>làm sạch, loại trùng,<br/>mâu thuẫn nhãn, leakage]
    B --> C[validate<br/>pandera schema]
  end
  subgraph Train["Training (DVC)"]
    C --> D1[train_baseline<br/>TF-IDF + LogReg]
    C --> D2[train_distilbert<br/>fine-tune DistilBERT]
    C --> D3[train_roberta<br/>fine-tune RoBERTa]
    D1 --> S[select<br/>champion / challenger]
    D2 --> S
    D3 --> S
    S --> F[fairness]
  end
  D1 & D2 & D3 --> E[(MLflow tracking)]
  S --> R[(Model Registry<br/>@champion @challenger)]
  subgraph Online["Phục vụ"]
    U[Client] --> API[FastAPI]
    S -->|champion.json| API
    API -->|unknown| H[human-review] -->|nhãn đúng| FB[(SQLite feedback<br/>che PII)]
  end
  subgraph CT["Continuous training"]
    SCH[scheduler] -->|GET /drift, /feedback/stats| API
    SCH --> RT[retrain<br/>challenger từ champion]
    FB --> RT
    RT -->|promote nếu không kém hơn| R
    RT -->|POST /admin/reload| API
  end
  API -->|/metrics| P[Prometheus] --> AM[Alertmanager]
  P --> G[Grafana]
```

## 2. Thành phần

| Thành phần | Trách nhiệm | Code |
|---|---|---|
| Ingestion + làm sạch | Tải AG News, giải mã ký tự lỗi, **che PII lũy đẳng (`mask_pii`) ngay từ bước prepare**, bảo toàn nguyên vẹn 7.600 mẫu `test` chuẩn (`preserve_test: true`), chỉ loại trùng / mâu thuẫn nhãn / leakage ở tập `train`, chia train/val 90/10 | `src/docclass/data.py`, `text.py` |
| Data quality | Schema pandera (`10..1000` ký tự khớp max thực tế 976 ký tự ~ 200 tokens của AG News) + thống kê phân vị ký tự/token (`p50, p95, p99, max`) + leakage = 0 | `src/docclass/validation.py` |
| Cấu hình đối xứng | Mọi siêu tham số ở `params.yaml` (cả 3 model học đối xứng 100% tập train & chấm trên 100% tập val); `params.cpu.yaml` (đối xứng 8.000 mẫu cho CPU); `params.ci.yaml` (đối xứng 4.000 mẫu cho CI) | `params.yaml`, `params.cpu.yaml`, `params.ci.yaml` |
| Baseline | TF-IDF 1-2 gram + Logistic Regression (đồng bộ `train_sample` và `mask_pii` với DistilBERT) | `src/docclass/models.py`, `train_baseline.py` |
| Model chính | RoBERTa fine-tune (champion) và DistilBERT fine-tune (challenger), cùng cách làm (`max_length=256`, **Head+Tail truncation 75%/25%** cho văn bản dài, lưu best epoch theo `val_loss`, hậu hiệu chỉnh **Temperature Scaling** trên tập `val`); RoBERTa phát hiện ngoài miền bằng khoảng cách **Mahalanobis**; wrapper MLflow pyfunc | `src/docclass/transformer.py`, `train_roberta.py`, `train_distilbert.py` |
| Đánh giá chung | Toàn bộ tập `val` (~11.960 mẫu) và `test` chuẩn (7.600 mẫu): accuracy, macro-F1, F1 từng lớp, ECE trước/sau calibration, OOD threshold không giám sát trên ID `val` + kiểm định zero-shot độc lập (`ood_auroc`, `ood_fpr95`), độ trễ `batch_size=1` có warm-up kèm ngữ cảnh phần cứng | `src/docclass/training.py`, `evaluate.py`, `ood.py` |
| Chọn model | Kiểm tra đối xứng `train_rows`, xét ngân sách độ trễ theo thiết bị (`p95_cpu <= 300ms`, `p95_cuda <= 50ms`, hỗ trợ `rebenchmark_on_select`), đăng ký MLflow Registry kèm `model_meta/` | `src/docclass/champion.py` |
| Serving | Nạp `@champion` trực tiếp từ MLflow Registry (Single Source of Truth) hoặc local fallback; hoán đổi con trỏ nguyên tử `RuntimeBundle` khi `/admin/reload` | `src/docclass/predictor.py`, `model_io.py`, `api/main.py` |
| Drift | PSI độ dài, JS từ vựng, OOV, PSI nhãn dự đoán, PSI độ tự tin (bộ đệm RAM đã che PII) | `src/docclass/drift.py`, `api/monitoring.py` |
| Continuous training | Cổng duyệt `verified` + lọc spam/bỏ phiếu đa số (`min_consensus_ratio=0.67`), cách ly mẫu trùng `test` (giữ `test` bất biến) hoặc `validation`, Replay phân tầng đa chiều + bộ nhớ feedback lịch sử, siết dung sai theo phương sai `fb_hold`, tính lại `reference_stats.json` & đồng bộ `dvc commit` | `src/docclass/feedback.py`, `scheduler.py`, `retrain.py` |
| Fairness | Theo chủ đề, nguồn tin, counterfactual giới tính và quốc gia | `src/docclass/fairness.py` |
| Semantic search | Chỉ mục vector cho toàn bộ bài AG News (không train lại), `POST /search` trả bài gần nhất theo cosine similarity | `src/docclass/search.py`, `api/main.py` |
| Cụm chủ đề | t-SNE + HDBSCAN trên vector của chỉ mục tìm kiếm, tên cụm từ từ khoá; `GET /topics`, `/topics/tree`, `/topics/{id}/examples`, `POST /topics/assign`, trường `topic` và `topic_label` của `/search` | `src/docclass/topics.py`, `api/main.py` |
| Chủ đề con | Cột `sub_label` và bảng `subtopics` trong SQLite feedback, `GET/POST /feedback/subtopics`; chỉ lưu, không đưa vào train | `src/docclass/feedback.py`, `api/main.py` |
| Hình chiếu 2D | t-SNE của TF-IDF (SVD 50 chiều) và `[CLS]` DistilBERT, silhouette trên không gian gốc | `src/docclass/projection.py` |

## 3. Luồng dữ liệu

### 3.1 Pipeline DVC

`dvc repro` chạy 8 stage theo DAG. Mỗi stage khai báo `deps`, `params`, `outs`, `metrics`; DVC băm nội dung để chỉ chạy lại phần thay đổi và ghi `dvc.lock`. Dữ liệu và model lớn (`data/raw`, `data/processed`, `models/baseline`, `models/distilbert`, `models/roberta`) nằm trong DVC cache và remote, không vào git; báo cáo và `models/champion.json` (`cache: false`) được commit để đọc trên GitHub.

Ba stage train phụ thuộc `reports/data_quality.json`, nên dữ liệu không qua kiểm tra thì không có model nào được train.

### 3.2 Chọn champion

1. Mỗi stage train log params, metrics, classification report, confusion matrix và model lên MLflow (baseline: flavor sklearn; DistilBERT, RoBERTa: pyfunc chứa checkpoint HF).
2. `select` đọc metrics, loại model không đạt ngưỡng (val macro-F1, p95 độ trễ), chọn model có val macro-F1 cao nhất.
3. Đăng ký hai model tốt nhất vào `agnews-classifier`, gán alias `champion` / `challenger`; ghi version vào `models/champion.json` (không sửa thư mục model vì đó là output của stage train).
4. Sao chép `reference_stats.json` của champion làm mốc so drift.

### 3.3 Phục vụ một request

```
POST /predict {text}
  → Predictor.predict: predict_proba (đo docclass_model_inference_seconds) → OODDetector.decide
       ├─ rỗng sau khi làm sạch          → unknown (empty_text)
       ├─ > 75% từ ngoài từ điển         → unknown (high_oov_ratio)
       ├─ điểm trong miền < ngưỡng       → unknown (low_confidence nếu dùng max proba,
       │                                            far_from_topics nếu dùng Mahalanobis)
       └─ còn lại                        → nhãn, route_to
  → metrics (nhãn, OOD, độ tự tin, độ dài), thêm vào cửa sổ drift
  → lưu (văn bản đã che PII, nhãn) theo request_id để nhận feedback
```

### 3.4 Continuous training

1. Người xử lý sửa nhãn qua `POST /feedback` (mặc định chờ duyệt ở trang `/review`, không cần đăng nhập; trang gọi `GET /admin/feedback`, `POST /admin/feedback/verify` và `/reject`).
2. Scheduler (mỗi 10 phút) hỏi `/drift` và `/feedback/stats`. Trigger `feedback` khi có ≥ 50 nhãn sạch đã xác thực; trigger `drift` khi có chỉ số drift vượt ngưỡng và ≥ 10 nhãn sạch mới. Chỉ đếm nhãn chưa qua vòng retrain nào, nên lần bị từ chối không lặp lại trên cùng dữ liệu.
3. **Bảo vệ tập test bất biến & lọc độc (`curate_feedback`):** Mọi feedback trùng với tập `test` chuẩn (7.600 mẫu) bị cách ly (`quarantine`) thay vì xóa dòng khỏi tập `test`; feedback trùng tập `validation` cũng bị cách ly, vì tập này dùng để hiệu chỉnh độ tự tin và chọn ngưỡng; các mẫu spam trùng lặp bị gộp về 1 mẫu duy nhất; mẫu mâu thuẫn nhãn dưới ngưỡng đồng thuận (`min_consensus_ratio = 0,67`) bị cách ly.
4. Feedback sạch chia phân tầng 80/20. Challenger cùng loại với champion:
   - **Baseline:** fit lại trên `train gốc + feedback lịch sử đã promote (1x) + feedback mới (trọng số giới hạn bởi max_feedback_ratio)`.
   - **DistilBERT:** chế độ `incremental` (fine-tune tiếp từ champion với `lr = 2e-5` trên `feedback mới + feedback lịch sử (1x) + 4.000 mẫu gốc lấy phân tầng đa chiều (label × source × độ dài)`, sau đó hiệu chỉnh lại **Temperature Scaling** trên tập `val`) hoặc chế độ `from_scratch` (đồng bộ 100% dữ liệu tích lũy như Baseline).
5. **Luật Promote có kiểm soát phương sai:** Chấm trên **toàn bộ tập `test` chuẩn bất biến (7.600 mẫu)** và tập `fb_hold`. Nếu `len(fb_hold) < 30` (phương sai cao), hệ thống tự động siết `effective_tolerance <= 0,0005` (không cho phép đánh đổi F1 tập test chuẩn lấy nhiễu của vài mẫu holdout), đồng thời không lớp nào được giảm quá `0,02` F1.
6. **Đồng bộ trạng thái sau Promote:** Bản cũ vào `models/archive/`, tính lại `reference_stats.json` trên dữ liệu đã kết hợp feedback mới (để cảnh báo drift không kêu oan sau khi model đã thích nghi), log `model_meta/` lên MLflow Registry với alias `@champion`, tự động `dvc commit` nếu chạy trên repo DVC, và gọi `POST /admin/reload` (hoán đổi nguyên tử `RuntimeBundle` + thu hồi VRAM).

### 3.5 Semantic search

Mô hình phân loại chỉ lưu trọng số, không lưu bài báo, nên muốn tìm bài phải so với chính bộ dữ liệu. `python -m docclass.search build` (`make search-index`) mã hoá trước mọi bài trong `data/processed` (train + val + test, khoảng 127 nghìn bài) và ghi `models/search_index/`: `vectors.npy` (float16, đã chuẩn hoá L2), `articles.csv`, `meta.json` (encoder, checkpoint, số chiều). Khi có truy vấn:

```
POST /search {query, k}
  → nạp chỉ mục lần đầu có người gọi (không làm chậm lúc khởi động; chưa có chỉ mục thì 503)
  → mã hoá câu bằng đúng encoder trong meta.json → tích vô hướng với mọi vector (= cosine) → top-k
```

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2` qua `transformers` (không thêm thư viện), 384 chiều, mean pooling, chạy được trên CPU. Model này được train để so độ giống nhau giữa các câu. Không dùng `[CLS]` của DistilBERT đã fine-tune vì vector đó dồn bài về 4 chủ đề, hai bài cùng chủ đề nhưng khác nội dung vẫn nằm sát nhau.
- **Dự phòng:** `SEARCH_ENCODER=auto` (mặc định) thử MiniLM, lỗi (không có mạng tới HuggingFace, không có torch) thì dùng TF-IDF 1-2 gram + TruncatedSVD 256 chiều. Bản dự phòng khớp chủ yếu theo từ khoá. Ép một loại bằng `--encoder minilm|tfidf`.
- **Quy mô:** 127.200 bài. Với MiniLM, vector 127.200 × 384 float16 khoảng 100 MB. Bản TF-IDF đo trên máy 4 nhân: dựng chỉ mục 52 giây, cả thư mục 150 MB, mỗi truy vấn khoảng 11 ms (tìm tuần tự bằng numpy, chưa cần FAISS). Thêm bài mới thì dựng lại chỉ mục.
- **Hạn chế của bản dự phòng:** TF-IDF chỉ khớp theo từ. Khi thử, câu "new smartphone with better camera" trả về các bài Sci/Tech chỉ trùng những từ chung như *new*, *tool*, dù dữ liệu có bài về điện thoại thông minh. MiniLM được chọn làm mặc định để xử lý kiểu câu này.
- Biến môi trường: `SEARCH_INDEX_DIR`, `SEARCH_ENCODER`, `SEARCH_CHECKPOINT`, `SEARCH_DEVICE`.

### 3.6 Chủ đề con trong feedback

`POST /feedback` nhận thêm `sub_label` tuỳ chọn. Bảng `subtopics (parent_label, name)` giữ danh sách tên, thêm mới qua `POST /feedback/subtopics`. `/demo` không có ô này, để không lẫn với chủ đề con là cụm HDBSCAN (mục 3.8); chỉ dùng qua API. Tên trùng (không phân biệt hoa thường, kể cả chữ có dấu) được gộp về tên đã có. DB cũ tự được `ALTER TABLE` thêm cột `sub_label` khi mở. Retrain chỉ đọc `text` và `correct_label`, nên model vẫn học 4 nhãn; muốn tự phân loại chủ đề con phải gom đủ nhãn rồi train model mới. `/feedback/stats` có `by_sub_label` để theo dõi đã gom được bao nhiêu.

### 3.7 Cụm chủ đề (HDBSCAN)

`python -m docclass.topics` (`make topics`) dùng lại vector của chỉ mục tìm kiếm, không mã hoá hay train lại gì:

1. t-SNE toàn bộ 127.200 bài xuống 2 chiều, chạy HDBSCAN (`min_cluster_size` bằng 0,3% số bài = 382, `min_samples=10`). Số cụm do thuật toán tự tìm, bài nằm giữa các vùng dày là nhiễu.
2. Đặt tên cụm bằng 3 từ có TF-IDF trong cụm cao hơn phần còn lại nhiều nhất. Lấy hiệu thay vì lấy TF-IDF cao nhất, vì từ như *game* cao ở mọi cụm thể thao.
3. Bài đã thuộc cụm thì giữ nguyên. Bài nhiễu được gán về tâm cụm gần nhất trong không gian 384 chiều; xa hơn 90% thành viên của cụm thì để trống. Không có bước này thì nhiều bài rõ chủ đề, như tin OPEC cắt sản lượng, không có tên cụm chỉ vì tạo thành nhóm nhỏ hơn `min_cluster_size`. Chạy nhanh bằng `python -m docclass.topics --n 12000`: tìm cụm trên mẫu phân tầng rồi gán các bài còn lại theo cùng cách.

Kết quả hiện tại (95 cụm; HDBSCAN xếp được 70,6% bài, sau bước gán là 91,4%) nằm ở [reports/topics.md](reports/topics.md). Trên máy 4 nhân, t-SNE toàn bộ mất gần 12 phút, HDBSCAN hơn 1 phút; chạy trên mẫu 12.000 bài mất khoảng nửa phút.

- **Vì sao HDBSCAN thay vì K-means:** không phải chọn trước số cụm, và không ép bài lạ vào cụm.
- **Hạn chế:** t-SNE bóp méo mật độ nên số cụm phụ thuộc tham số và cỡ mẫu (thử trên toàn bộ bài với `min_samples=10`: 66 cụm khi `min_cluster_size=500`, 174 cụm khi bằng 200; `min_samples` từ 30 trở lên với `min_cluster_size=500` thì gần như mọi bài dồn vào một cụm). Tên cụm do máy ghép. Vì vậy cụm chỉ để khám phá và chú thích kết quả tìm kiếm, không phải nhãn, và không tự thêm vào danh sách chủ đề con của feedback.
- Dựng lại chỉ mục thì phải chạy lại `make topics`; cụm của chỉ mục cũ bị bỏ qua khi nạp.

### 3.8 Chủ đề lớn và chủ đề con

`GET /topics/tree` xếp cụm thành hai tầng, tính từ `topics.json` đã có nên không phải phân cụm lại:

- **Chủ đề lớn** là 4 nhãn AG News. **Chủ đề con** là các cụm HDBSCAN, mỗi cụm thuộc nhãn chiếm nhiều bài nhất trong cụm.
- Cụm có nhãn chính dưới 70% (`MIXED_BELOW`) mang cờ `mixed`: 8 cụm, khoảng 17.000 bài, ví dụ *oracle · peoplesoft · takeover* chỉ có 50% là Business.
- `GET /topics/{id}/examples` trả các bài gần tâm cụm nhất, bỏ bài trùng nội dung.
- `/search` trả thêm `topic_label`, chủ đề lớn của cụm. Giá trị này có thể khác `label` của riêng bài: một bài về Sharapova có nhãn gốc World nhưng nằm trong cụm quần vợt thuộc Sports.
- **Vì sao dùng 4 nhãn thay vì để máy gom cụm thành nhóm lớn:** khớp với model phân loại và không phải đặt tên thêm một tầng nhóm. Đổi lại, cụm nằm giữa hai nhãn vẫn phải xếp vào một nhãn, nên cần cờ `mixed`.
- **Chủ đề con của bài mới** (`POST /topics/assign`, `/demo` gọi sau khi Predict): mã hoá bài bằng encoder của chỉ mục, lấy 15 bài gần nhất, chọn cụm chiếm ít nhất một nửa số bài đó, không đủ thì trả `null`. `/predict` và model phân loại không đổi, nên không phải train lại.
- Đo trên 7.600 bài test, chỉ cho tìm lân cận trong train + val: gán được 82% số bài; trong các bài được gán và vốn có cụm, 96,1% đúng cụm (cách theo tâm cụm gần nhất: 86,0%). Cụm được tìm trên toàn bộ kho bài gồm cả test, nên đây là mức khớp với kết quả phân cụm, không phải độ chính xác trên nhãn chủ đề con do người gán.
- Chủ đề con không bị ép theo nhãn dự đoán. Khi cụm chủ yếu thuộc nhãn khác, `/demo` ghi chú rõ.

## 4. Lựa chọn công nghệ

| Lựa chọn | Lý do | Phương án khác |
|---|---|---|
| RoBERTa làm model chính | Chính xác nhất trong 8 model đã thử (macro-F1 0,949), phát hiện ngoài miền tốt nhất, p95 39 ms trên CPU vẫn dưới ngưỡng 300 ms | DistilBERT (challenger): nhanh gấp khoảng 2 lần, macro-F1 0,943, train được trên CPU với tập con. BERT-base: 0,941, kém cả hai |
| Baseline TF-IDF + LogReg | Mốc so sánh rẻ, giải thích được chính xác, dự phòng khi model Transformer chậm | LinearSVM, Naive Bayes |
| Vòng lặp train tự viết thay `Trainer` | Ngắn, dễ trình bày, ít phụ thuộc (không cần `accelerate`, `datasets`) | HuggingFace `Trainer` |
| pandera | Schema khai báo bằng Python, gom lỗi theo từng check, nhẹ | Great Expectations: mạnh hơn nhưng cấu hình nhiều |
| DVC | Version dữ liệu + pipeline tái lập được, `dvc exp` so sánh thí nghiệm | Chỉ dùng MLflow; Airflow cho orchestration |
| MLflow | Tracking + registry + alias champion/challenger | Weights & Biases |
| Scheduler đơn giản (`scheduler.py`) cho continuous training; GitHub Actions cron (`.github/workflows/retrain.yml`) kiểm tra tái lập hằng tuần | Đủ cho đồ án, không thêm service nặng | Airflow / Prefect, webhook từ Alertmanager |
| GitHub Actions cho CI/CD (`.github/workflows/ci.yml`) | Miễn phí cho repo public, tích hợp sẵn với GitHub và GHCR | GitLab CI, Jenkins |
| Khoảng cách Mahalanobis cho OOD (RoBERTa) | Không cần dữ liệu OOD lúc train, ngưỡng chọn theo coverage; bắt 86% văn bản ngoài miền so với 47% nếu dùng max-probability | Max-probability (DistilBERT, baseline đang dùng), energy score |
| SQLite feedback | Không thêm service | PostgreSQL khi nhiều replica |
| FastAPI + Prometheus + Grafana | Chuẩn phổ biến, cấu hình bằng file | BentoML, ELK |

## 5. Trade-off

- **Độ chính xác vs độ trễ:** baseline phục vụ hàng nghìn văn bản/giây trên 1 CPU; DistilBERT (p95 19,9 ms) và RoBERTa (39,0 ms) chậm hơn hàng chục đến hơn trăm lần trên CPU. Luật chọn champion có ngưỡng p95 (`select.max_latency_p95_ms`) để model chính xác hơn nhưng quá chậm không được deploy.
- **Train trên CPU:** DistilBERT trên 8.000 bài có thể chưa thắng baseline trên 107.640 bài; GPU với toàn bộ dữ liệu mới thể hiện đúng sức của model. Champion/challenger giúp quyết định dựa trên số đo thay vì giả định.
- **Coverage vs độ chính xác:** ngưỡng OOD cao hơn thì nhiều văn bản sang human-review hơn nhưng văn bản tự động định tuyến chính xác hơn. Mặc định giữ 95% văn bản trong miền (`eval.ood_target_coverage`).
- **Học liên tục vs ổn định:** retrain tự động có thể học theo nhãn sai; luật promote có điều kiện và tập test cố định đổi lại tốc độ cập nhật chậm hơn. Fine-tune tiếp DistilBERT có replay dữ liệu gốc để hạn chế quên.
- **Mở rộng:** API gần như không trạng thái (trừ cache request_id và cửa sổ drift trong bộ nhớ); khi chạy nhiều replica cần PostgreSQL cho feedback, Redis cho cache và tính drift tập trung.

### 5.1 Khả năng mở rộng, chi phí, độ phức tạp

| Khía cạnh | Thiết kế hiện tại | Khi tải tăng 10 lần (khoảng 50.000 tin/ngày) | Chi phí và độ phức tạp |
|---|---|---|---|
| Phục vụ | 1 container API, 1 worker uvicorn | Vẫn đủ với baseline (khoảng 10.000 tin/giây theo lô). Với RoBERTa (khoảng 36 tin/giây theo lô) vẫn đủ cho lưu lượng trung bình; giờ cao điểm cần nhiều replica sau load balancer, hoặc 1 GPU nhỏ | Thêm replica cần chuyển cache `request_id` và cửa sổ drift ra Redis |
| Lưu feedback | SQLite trên volume chung | PostgreSQL | Thêm 1 service, cần migration |
| Train | CPU local hoặc Colab GPU khi cần | Job GPU theo lịch (cloud spot instance) | Baseline gần như miễn phí (khoảng 76 giây CPU); DistilBERT, RoBERTa đầy đủ cần GPU vài chục phút mỗi lần |
| Điều phối | Scheduler tự viết + cron GitHub Actions | Prefect hoặc Airflow khi có nhiều pipeline | Ít service hơn đổi lại ít tính năng retry và lịch sử chạy hơn |
| Giám sát | 1 Prometheus, 1 Grafana | Đủ ở quy mô này; thêm remote storage khi cần giữ dữ liệu lâu | Gần như không đổi |

Nhóm chọn cấu hình gọn nhất chạy được trên 1 máy: toàn bộ stack có chi phí hạ tầng bằng 0 (Docker Compose local, GitHub Actions miễn phí), đổi lại chưa có tính sẵn sàng cao.

## 6. Triển khai (Docker Compose)

```mermaid
flowchart TB
  subgraph compose["docker-compose.yml"]
    MLF["mlflow :5000<br/>tracking + registry"]
    TR["trainer<br/>scripts/run_pipeline.sh<br/>(chạy 1 lần rồi thoát)"]
    API["api :8000<br/>FastAPI + /demo"]
    SCH["scheduler<br/>kiểm tra drift / feedback mỗi 10 phút"]
    RT["retrainer<br/>profile retrain, chạy tay"]
    PR["prometheus :9090"]
    AM["alertmanager :9093"]
    GR["grafana :3000"]
  end
  VOL[("volumes: models/, data/, reports/,<br/>feedback-data, mlflow-data, hf-cache")]
  TR -->|log + register| MLF
  TR --> VOL
  API -->|nạp @champion| VOL
  SCH -->|GET /drift, /feedback/stats| API
  SCH -->|retrain, promote| MLF
  SCH -->|POST /admin/reload| API
  RT --> MLF
  PR -->|scrape /metrics| API
  PR --> AM
  GR --> PR
```

Thứ tự khởi động: `mlflow` healthy → `trainer` hoàn tất → `api` healthy → `scheduler`, `prometheus` → `grafana`, `alertmanager`.

## 7. CI/CD

```mermaid
flowchart LR
  PUSH["push / pull request"] --> LINT["lint<br/>ruff"]
  LINT --> TEST["test<br/>dvc repro (params.ci.yaml,<br/>DistilBERT tí hon) + pytest + coverage"]
  TEST --> DOCKER["docker<br/>build image, train baseline,<br/>smoke test /predict /explain OOD /metrics"]
  DOCKER -->|chỉ khi push vào main| GHCR["push image lên GHCR"]
  CRON["cron thứ Hai 02:00 UTC<br/>hoặc bấm tay"] --> RETRAIN["retrain.yml<br/>baseline đủ dữ liệu (lịch) hoặc DistilBERT CPU (bấm tay),<br/>model validation, upload models + reports"]
```

- `ci.yml` chạy cho mọi push và pull request vào `main`, `develop`. Pull request chỉ được merge khi cả 3 job xanh.
- `retrain.yml` **không phải continuous training**: GitHub Actions không đọc được feedback của hệ thống đang chạy, nên retrain thật nằm ở `scheduler.py` (drift hoặc đủ nhãn mới → challenger → gate → promote). Theo lịch, workflow này là **kiểm tra tái lập**: train lại baseline từ đầu trên đủ dữ liệu (`params.yaml`), chọn champion, chạy model validation; kết quả phải khớp số đã báo cáo (test macro-F1 khoảng 0,919), lệch là pipeline hỏng do thư viện hoặc dữ liệu nguồn đổi. Bấm tay với `mode=distilbert-cpu` để fine-tune `distilbert-base-uncased` thật trên CPU (`params.cpu.yaml`, 8.000 bài, khoảng 40 phút).
- DistilBERT tí hon (khởi tạo ngẫu nhiên, F1 khoảng 0,5) chỉ dùng trong `ci.yml` để kiểm tra code chạy được, không dùng để đo chất lượng.

