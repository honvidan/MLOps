# Hướng dẫn triển khai và vận hành

## 1. Triển khai

### Yêu cầu

- Docker Desktop (hoặc Docker Engine + Compose v2), khoảng 3 GB RAM trống.
- Mạng để tải AG News (khoảng 31 MB, từ GitHub) ở lần chạy đầu.

### Dựng stack

```bash
echo "ADMIN_TOKEN=$(openssl rand -hex 16)" >> .env   # chỉ làm một lần; .env không được commit
docker compose up -d --build
docker compose logs -f trainer     # pipeline: download → prepare → validate → train 2 model → select → fairness
```

Thứ tự khởi động: `mlflow` (healthy) → `trainer` (chạy `scripts/run_pipeline.sh` rồi thoát) → `api` (healthy) → `scheduler`, `prometheus` → `grafana`, `alertmanager`.

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `FORCE_TRAIN` | `0` | `1` để train lại dù đã có model champion |
| `SKIP_DISTILBERT` | `0` | `1` để chỉ train baseline (demo nhanh) |
| `DISTILBERT_ARGS` | rỗng | ghi đè params, vd `--train-sample 2000 --max-length 64` |
| `MODEL_NAME` | rỗng (champion) | `baseline`, `distilbert` hoặc `roberta` để ép API dùng model đó |
| `MLFLOW_MODEL_URI` | rỗng | vd `models:/agnews-classifier@champion` để API nạp từ registry |
| `INFERENCE_DEVICE` | tự chọn | `cpu` / `cuda` cho DistilBERT, RoBERTa khi phục vụ |
| `OOD_THRESHOLD` | lấy từ metadata | ghi đè ngưỡng OOD khi chạy |
| `ADMIN_TOKEN` | bắt buộc | mật khẩu cho `/admin/*`, gửi qua header `X-Admin-Token` (scheduler tự gửi). Chạy API ngoài Docker mà không đặt thì `/admin/*` bị khoá |
| `FEEDBACK_DEFAULT_VERIFIED` | `0` | `0`: feedback chờ duyệt ở trang `/review` (hoặc `POST /admin/feedback/verify`); `1`: nhận luôn, chỉ dùng khi thử |
| `DRIFT_WINDOW`, `DRIFT_EVERY` | 500, 50 | kích thước cửa sổ drift và tần suất tính lại |
| `GRAFANA_PASSWORD` | `admin` | mật khẩu admin Grafana |
| `SEARCH_INDEX_DIR` | `models/search_index` | chỉ mục cho `/search`; dựng bằng `docker compose run --rm trainer python -m docclass.search build` (hoặc `make search-index` khi chạy local) |
| (cụm chủ đề) | | sau khi có chỉ mục, chạy `make topics` (Docker: `docker compose run --rm trainer python -m docclass.topics`) rồi khởi động lại API; `/search` trả thêm `topic`, `GET /topics` liệt kê các cụm, `GET /topics/tree` xếp cụm theo 4 chủ đề lớn, `POST /topics/assign` tìm chủ đề con cho một bài mới |
| `SEARCH_ENCODER` | `auto` | `minilm`, `tfidf` hoặc `auto` (thử MiniLM, lỗi thì TF-IDF) |

Trên Linux, API chạy với user uid 1000 và cần ghi `data/feedback/`. Nếu gặp lỗi quyền: `mkdir -p data/feedback && sudo chown -R 1000 data/feedback`.

Image dùng torch bản CPU. Build cho GPU: `docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 .` và chạy container với `--gpus all`.

### Train DistilBERT trên GPU

Dùng `notebooks/train_distilbert_colab.ipynb`, hoặc trên máy có GPU sửa `params.yaml` (`distilbert.train_sample: null`, `epochs: 2`, `batch_size: 32`) rồi `dvc repro`. Kết quả mang về máy: chép `models/distilbert/` và `reports/metrics_distilbert.json`, chạy `dvc commit train_distilbert && dvc repro select`.

## 2. Vận hành hằng ngày

| Việc | Lệnh / nơi xem |
|---|---|
| Kiểm tra sống | `curl localhost:8000/health` |
| Model đang chạy | `curl localhost:8000/model/info` |
| Tỉ lệ unknown, drift, latency | Grafana → folder *AG News MLOps* |
| Cảnh báo đang bật | http://localhost:9090/alerts hoặc http://localhost:9093 |
| Feedback đang chờ | `curl localhost:8000/feedback/stats` |
| So sánh các lần train | MLflow → experiment `agnews-classification`; `dvc metrics show`, `dvc exp show` |
| Drift hiện tại | `curl localhost:8000/drift` |
| Quyết định retrain gần nhất | `reports/last_retrain.json`, `docker compose logs scheduler` |

## 3. Xử lý cảnh báo

| Alert | Ý nghĩa | Hướng xử lý |
|---|---|---|
| `AgNewsApiDown` | API chết | `docker compose logs api`, `docker compose restart api` |
| `HighLatencyP95` | p95 `/predict` > 250 ms | So với panel độ trễ model: nếu model chậm thì giảm `max_length`, dùng GPU hoặc tạm `MODEL_NAME=baseline`; nếu overhead service cao thì tăng worker/replica. `/explain` (LIME) chậm, đừng gọi cho mọi request |
| `SlowModelInference` | p95 riêng phần model > 200 ms | CPU quá tải hoặc văn bản dài bất thường |
| `HighErrorRate` | > 5% request lỗi 5xx | Xem log, thường do model/metadata hỏng sau retrain → khôi phục bản trong `models/archive/` rồi `/admin/reload` |
| `HighOutOfDomainRate` | > 20% văn bản thành `unknown` | Xem mẫu trong hàng đợi human-review. Nếu là chủ đề mới hợp lệ: thu nhãn và cân nhắc thêm lớp. Nếu là spam: lọc ở đầu vào |
| `TextVocabularyDrift`, `DocumentLengthDrift` | Văn bản đến khác dữ liệu train | So sánh nguồn văn bản mới; thu feedback và retrain |
| `PredictedLabelShift` | Tỉ lệ các nhãn dự đoán lệch mạnh | Có thể do sự kiện thật (mùa giải thể thao) hoặc lỗi; đối chiếu với feedback |
| `ConfidenceDrop` | Model kém tự tin hơn bình thường | Dấu hiệu concept drift; ưu tiên retrain |
| `DriftDetected` | Có chỉ số drift vượt ngưỡng `params.yaml` | Scheduler sẽ retrain khi đủ 10 nhãn mới; ưu tiên cho người xử lý gán nhãn mẫu gần đây |
| `HighCorrectionRate` | > 10% dự đoán bị sửa | Scheduler retrain khi đủ 50 feedback; hoặc chạy tay |

## 4. Retrain

Tự động: service `scheduler` (xem README mục 7). Chạy tay:

```bash
docker compose --profile retrain run --rm retrainer          # trong Docker (--force)
python -m docclass.retrain --trigger manual --reload-url http://localhost:8000/admin/reload
python -m docclass.scheduler --api-url http://localhost:8000 --once   # kiểm tra luật 1 lần
```

Kết quả ghi ở `reports/last_retrain.json` và MLflow (run `retrain_<model>`, tag `trigger`, `decision`):

```json
{"status": "promoted", "trigger": "drift", "model_name": "baseline", "feedback_used": 13, "feedback_holdout": 4,
 "champion":   {"test_macro_f1": 0.8958, "feedback_accuracy": 0.25},
 "challenger": {"test_macro_f1": 0.8967, "feedback_accuracy": 0.75},
 "drift": {"length_psi": 1.44, "label_psi": 0.90, "confidence_psi": 0.41}, "new_version": "3"}
```

`rejected` nghĩa là model cũ được giữ; model bị từ chối vẫn là một version trên MLflow (tag `decision=rejected`) nhưng không nhận alias. Số feedback đó không tự kích hoạt retrain nữa; scheduler chờ đủ feedback mới.

### Rollback

```bash
rm -r models/distilbert && cp -r models/archive/distilbert_v<cũ>_<thời gian> models/distilbert
curl -X POST -H "X-Admin-Token: $ADMIN_TOKEN" localhost:8000/admin/reload
```

Hoặc trên MLflow gán lại alias `champion` cho version cũ và chạy API với `MLFLOW_MODEL_URI=models:/agnews-classifier@champion`.

## 5. Tự chạy thử các tính năng

> Đây là các bước để tự khám phá hệ thống. Kịch bản cho buổi thuyết trình là [DEMO_SCRIPT.md](DEMO_SCRIPT.md); trong buổi đó **không** chạy bước 6 dưới đây, vì sẽ fine-tune RoBERTa trên CPU.

1. `dvc dag` và `reports/data_quality.md`: pipeline DataOps, các check pandera, số bài bị loại.
2. MLflow: so sánh RoBERTa, DistilBERT và baseline (accuracy, độ trễ, kích thước); Model Registry `agnews-classifier` với alias `champion` / `challenger`.
3. Trang http://localhost:8000/demo: dán một tin thể thao → Sports, `sports-desk`; bấm *Explain* để thấy từ quyết định. Dán công thức nấu ăn → `unknown`.
4. `make simulate` rồi `make simulate-ood`: tỉ lệ unknown trên Grafana tăng, alert `HighOutOfDomainRate` bật sau khoảng 1 phút. Chỉ panel độ trễ request và độ trễ model.
5. `make simulate-drift`: `curl localhost:8000/drift` báo `drift_detected: true`, alert `DriftDetected`.
6. `export $(grep ADMIN_TOKEN .env)` rồi `make simulate-feedback`, chờ scheduler (hoặc `python -m docclass.scheduler --once`). Script lấy bài từ tập `validation` nên feedback bị cách ly và retrain trả `skipped`: `excluded_val_overlap` cho thấy lớp chống rò rỉ hoạt động. Muốn thấy retrain thật thì cần đủ feedback đã duyệt từ bài ngoài AG News; khi được promote, `/model/info` và MLflow có version mới, panel *Số lần nạp model mới* tăng.
7. GitHub Actions: CI chạy `dvc repro` + test + Docker; `retrain.yml` kiểm tra tái lập hằng tuần (baseline đủ dữ liệu), bấm tay để fine-tune DistilBERT thật trên CPU.
