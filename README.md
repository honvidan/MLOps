# AG News Classification: hệ thống MLOps end-to-end với RoBERTa

[![CI/CD](https://github.com/honvidan/MLOps/actions/workflows/ci.yml/badge.svg)](https://github.com/honvidan/MLOps/actions/workflows/ci.yml)

Đồ án môn MLOps: phân loại tin tức tiếng Anh vào 4 chủ đề (World, Sports, Business, Sci/Tech) bằng **RoBERTa fine-tune** (model chính, đang là champion), so sánh với **DistilBERT fine-tune** (challenger) và baseline **TF-IDF + Logistic Regression** theo cơ chế champion / challenger. Dự án bao trọn vòng đời:

| Mảng | Thành phần | Công cụ |
|---|---|---|
| **DataOps** | Tải dữ liệu, làm sạch, loại trùng / mâu thuẫn nhãn / rò rỉ train-test, kiểm tra chất lượng, version dữ liệu và pipeline | Python, **pandera**, **DVC** |
| **DevOps** | Quản lý mã nguồn, đóng gói, CI/CD, giám sát hệ thống (request rate, lỗi, **độ trễ request và độ trễ model**) | Git, **Docker / Compose**, **GitHub Actions**, **Prometheus + Grafana + Alertmanager** |
| **MLOps** | Theo dõi thí nghiệm, Model Registry (alias `champion` / `challenger`), **phát hiện drift**, **retrain tự động**, quality gate trước khi deploy | **MLflow**, FastAPI, scheduler |

## 1. Bài toán

Bối cảnh doanh nghiệp, use case, yêu cầu chức năng / phi chức năng, chỉ số thành công cấp kinh doanh, phạm vi và ràng buộc: xem [docs/PROBLEM_DEFINITION.md](docs/PROBLEM_DEFINITION.md).

| | |
|---|---|
| **Dữ liệu** | [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv): 120.000 bài train + 7.600 bài test, 4 lớp cân bằng. Mỗi bài = tiêu đề + mô tả ngắn. |
| **Kiểu bài toán** | Phân loại văn bản **phẳng, đơn nhãn** (1 model, 4 lớp). |
| **Model chính** | `roberta-base` fine-tune, `max_length=256` kèm Head+Tail truncation & Temperature Scaling, phát hiện ngoài miền bằng khoảng cách Mahalanobis. Học trên toàn bộ tập train (107.640 bài). |
| **Challenger** | `distilbert-base-uncased` fine-tune (66M tham số), cùng tập train; máy không GPU dùng `PARAMS_FILE=params.cpu.yaml` (8.000 bài). |
| **Baseline** | TF-IDF (1-2 gram) + Logistic Regression: train khoảng 76 giây, suy luận dưới 1 ms. |
| **Đầu ra API** | Nhãn, độ tự tin, top-3, bộ phận nhận tin (`route_to`), cờ ngoài miền (`unknown` → `human-review`). |

### Chỉ số thành công

| Cấp | Chỉ số | Mục tiêu |
|---|---|---|
| Model | Macro-F1 trên test | ≥ 0,90 (RoBERTa đạt 0,949, baseline 0,919) |
| Model | F1 lớp thấp nhất | ≥ 0,85 |
| Model | Phát hiện văn bản ngoài miền (58 mẫu không phải tin tức) | AUROC ≥ 0,8 (RoBERTa đạt 0,975) |
| Hệ thống | p95 độ trễ `/predict` | < 250 ms cho cả request, cảnh báo `HighLatencyP95`. Riêng RoBERTa trên CPU: 39 ms ở M3 Pro, nhưng 290 ms ở Colab, tức **chưa đạt trên CPU yếu**. Ngưỡng 300 ms ở mục 6 là cho riêng model khi chọn champion |
| Hệ thống | Tỉ lệ lỗi 5xx | < 5% |
| Vận hành | Tỉ lệ dự đoán bị người dùng sửa | ≤ 10% / giờ, cảnh báo `HighCorrectionRate` |

## 2. Kiến trúc

```
              ┌──────────────────── DVC pipeline (dvc.yaml + params.yaml) ────────────────────┐
 AG News ─► download ─► prepare ─► validate ─┬─► train_baseline   (TF-IDF + LogReg) ─┐
                        làm sạch,   pandera  ├─► train_distilbert (DistilBERT)      ─┼─► select ─► fairness
                        chống leak           └─► train_roberta    (RoBERTa)         ─┘   champion/challenger
              └───────────────────────────────────────────────────────────────────────────────┘
                              │ params, metrics, model                     │ register + alias
                              ▼                                            ▼
                        MLflow tracking ─────────────────────► Model Registry "agnews-classifier"
                                                                @champion   @challenger
 Client ─► FastAPI /predict /explain /feedback /search /drift /metrics  ◄── nạp champion
              │                              │
              ▼                              ▼
         Prometheus ─► Alertmanager    SQLite feedback (che PII)
              │                              │
              ▼                              ▼
           Grafana              scheduler: có drift? đủ feedback? ─► retrain challenger từ champion
                                ─► so sánh trên test cố định ─► promote ─► POST /admin/reload
```

Chi tiết thiết kế và trade-off: [ARCHITECTURE.md](ARCHITECTURE.md).

## 3. Cấu trúc thư mục

```
├── dvc.yaml, params.yaml     # pipeline DVC 8 stage + toàn bộ siêu tham số (params.ci.yaml: bản nhỏ cho CI)
├── src/docclass/
│   ├── data.py               #   DataOps: download, làm sạch, loại trùng/leakage, chia train/val/test
│   ├── validation.py         #   kiểm tra chất lượng dữ liệu bằng pandera
│   ├── models.py             #   baseline TF-IDF + LogReg
│   ├── transformer.py        #   DistilBERT, RoBERTa: fine-tune (CPU/GPU, fp16), wrapper MLflow pyfunc
│   ├── train_baseline.py     #   stage train baseline
│   ├── train_distilbert.py   #   stage train DistilBERT
│   ├── train_roberta.py      #   stage train RoBERTa, hoặc nhận model đã train sẵn (--pretrained)
│   ├── training.py           #   đánh giá chung (cùng tập val/test), log MLflow, metadata
│   ├── champion.py           #   stage select: champion/challenger + Model Registry
│   ├── experiments.py        #   9 cấu hình baseline + learning curve, log MLflow
│   ├── figures.py            #   biểu đồ đánh giá -> reports/figures/
│   ├── projection.py         #   hình chiếu 2D TF-IDF và DistilBERT (t-SNE) cho slide
│   ├── topics.py             #   phân cụm kho bài (HDBSCAN), đặt tên cụm bằng từ khoá
│   ├── search.py             #   semantic search: chỉ mục vector + tìm bài gần nhất (cosine)
│   ├── retrain.py            #   continuous training: challenger vs champion, promote có điều kiện
│   ├── scheduler.py          #   retrain tự động khi có drift / đủ feedback
│   ├── drift.py              #   PSI độ dài, JS từ vựng, PSI nhãn, PSI độ tự tin
│   ├── ood.py, explain.py    #   phát hiện ngoài miền, LIME
│   ├── predictor.py, model_io.py   # nạp champion (local hoặc từ registry) và phục vụ
│   └── fairness.py, feedback.py, text.py, evaluate.py, params.py, config.py
├── api/                      # FastAPI: endpoint, Prometheus metrics, trang /demo
├── tests/                    # 139 test: data quality, model, API, retrain, DistilBERT, RoBERTa, scheduler, search
├── monitoring/               # prometheus.yml, alert_rules.yml, alertmanager.yml, grafana/
├── notebooks/                # demo_pipeline_colab, experiments_report, train_distilbert_colab (GPU)
├── scripts/                  # run_pipeline.sh, simulate_traffic.py, build_dashboard.py, make_tiny_distilbert.py
├── .github/workflows/        # ci.yml (lint → DVC pipeline + test → Docker + GHCR), retrain.yml (kiểm tra tái lập hằng tuần)
├── Dockerfile, docker-compose.yml, Makefile
└── docs/                     # PROBLEM_DEFINITION, EXPERIMENTS, USER_GUIDE, RESPONSIBLE_AI, DEMO_SCRIPT
```

## 4. Cài đặt và chạy

Yêu cầu: Python 3.11+ (đã thử 3.13), Git, khoảng 4 GB RAM. Lần đầu cần mạng để tải AG News (31 MB) và `distilbert-base-uncased` (khoảng 260 MB).

### 4.1 Chạy local với DVC (khuyến nghị khi phát triển)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
make install-cpu-torch   # chỉ Linux không có GPU: torch bản CPU cho nhẹ
make install             # requirements-dev.txt (torch, transformers, mlflow, pandera, dvc, ...)
git init && git add . && git commit -m "init"          # DVC cần repo git

dvc repro                # download → prepare → validate → train_baseline → train_distilbert → train_roberta → select → fairness
dvc dag                  # xem DAG
dvc metrics show         # bảng metric của mọi stage
make mlflow-ui           # http://localhost:5000
make test                # 139 test
make serve               # http://localhost:8000/docs và /demo
```

`dvc repro` chỉ chạy lại stage có thay đổi: sửa mục `baseline` trong `params.yaml` thì DistilBERT không phải train lại. Thử nhanh không sửa file: `dvc exp run -S distilbert.train_sample=2000`, xem bằng `dvc exp show`. Đẩy dữ liệu và model lên remote: `dvc push` (mặc định thư mục `../dvc-storage` cạnh repo; đổi sang Google Drive / S3 trong `.dvc/config`).

Thời gian ước tính trên laptop CPU 4 nhân: baseline khoảng 1 phút; DistilBERT 8.000 bài, 1 epoch khoảng 20-30 phút, cộng vài phút đánh giá trên 7.600 bài test. Muốn nhanh hơn: giảm `distilbert.train_sample` hoặc `max_length` trong `params.yaml`.

Không có mạng tới HuggingFace? `make ci-pipeline` chạy toàn bộ pipeline với một DistilBERT tí hon khởi tạo ngẫu nhiên (chỉ để kiểm tra code, không dùng số liệu).

### 4.2 Train DistilBERT trên GPU (Colab)

Tạo file zip từ repo bằng `git archive --format=zip --prefix=agnews-mlops/ -o agnews-mlops.zip HEAD`. Đặt `agnews-mlops.zip` và [notebooks/train_distilbert_colab.ipynb](notebooks/train_distilbert_colab.ipynb) vào `My Drive/agnews-mlops/`, mở notebook bằng Colab (Runtime → GPU T4) và Run all; kết quả lưu về `My Drive/agnews-mlops/results/`. Hoặc trên máy có GPU:

```bash
python -m docclass.train_distilbert --train-sample 0 --epochs 2 --batch-size 32   # 0 = toàn bộ 108k bài
```

Đã có sẵn model fine-tune trên cùng tập train (vd. `roberta_base/model` do notebook so sánh 8 model lưu trên Drive) thì không cần train lại:

```bash
python -m docclass.train_roberta --pretrained <thư mục model>      # hiệu chỉnh, học ngưỡng ngoài miền, chấm lại
python -m docclass.champion && python -m docclass.fairness        # chọn champion
python -m pytest tests/test_model_validation.py                   # bộ kiểm tra trước deploy
dvc commit -f                                                     # ghi nhận, để `dvc repro` không train lại
```

Trên GPU code tự dùng `cuda` và fp16 (`distilbert.device: auto`, `fp16: true`). Để kết quả GPU đi vào pipeline DVC, đặt các giá trị đó trong `params.yaml` (vd. `train_sample: null`, `epochs: 2`, `batch_size: 32`) rồi chạy `dvc repro` trên máy GPU, hoặc tải `models/distilbert/` về và chạy `dvc commit train_distilbert && dvc repro select`.

### 4.3 Docker Compose (chạy cả hệ thống)

```bash
echo "ADMIN_TOKEN=$(openssl rand -hex 16)" >> .env   # chỉ làm một lần; .env không được commit
docker compose up -d --build                     # lần đầu train baseline và DistilBERT (trên CPU khá lâu)
SKIP_DISTILBERT=1 docker compose up -d --build   # demo nhanh: chỉ baseline
docker compose logs -f trainer scheduler
```

RoBERTa không được train trong container vì rất chậm khi không có GPU. Đặt model đã train vào `models/roberta/` rồi chạy:

```bash
MODEL_NAME=roberta docker compose up -d
```

| Service | URL | Ghi chú |
|---|---|---|
| API (Swagger) | http://localhost:8000/docs | `/demo`: trang thử dự đoán, tô màu từ, gửi feedback; `/review`: duyệt feedback (cần `ADMIN_TOKEN`) |
| MLflow | http://localhost:5000 | experiment `agnews-classification`, registered model `agnews-classifier` |
| Prometheus | http://localhost:9090 | tab *Alerts* |
| Alertmanager | http://localhost:9093 | |
| Grafana | http://localhost:3000 | admin / admin, folder *AG News MLOps* |

`/admin/*` cần header `X-Admin-Token`; thiếu `ADMIN_TOKEN` thì Compose báo lỗi và không khởi động. Trừ API, các cổng chỉ mở cho chính máy chạy Docker.

Service `scheduler` tự kiểm tra drift và feedback mỗi 10 phút (`retrain.check_interval_s`).

### 4.4 Demo giám sát và retrain tự động

```bash
export $(grep ADMIN_TOKEN .env)          # để duyệt feedback và nạp lại model
export PYTHONPATH=src:.                  # Windows PowerShell: $env:PYTHONPATH="src;."
make simulate            # traffic bình thường
make simulate-ood        # văn bản ngoài miền -> alert HighOutOfDomainRate
make simulate-drift      # email dài, toàn Sci/Tech -> /drift báo drift_detected, alert DriftDetected
make simulate-feedback   # sửa nhãn các dự đoán sai
python -m docclass.scheduler --api-url http://localhost:8000 --once   # hoặc chờ service scheduler
curl localhost:8000/model/info          # version mới sau khi promote
```

Luồng này đã được chạy thử (với baseline, cấu hình CI): sau `simulate-drift`, `/drift` báo `length_psi` 1,44, `label_psi` 0,90, `confidence_psi` 0,49 (ngưỡng 0,25). Khi có 17 feedback, scheduler kích hoạt retrain với trigger `drift`; challenger đạt macro-F1 test 0,8967 so với 0,8958 của champion, accuracy trên feedback giữ lại 0,75 so với 0,25, được promote thành version 3 và API tự nạp lại (`docclass_model_reloads_total` = 1).

## 5. Pipeline DataOps

| Stage | Làm gì | Output |
|---|---|---|
| `download` | Tải `train.csv`, `test.csv` | `data/raw/ag_news/` |
| `prepare` | Giải mã ký tự lỗi của AG News (`#39;` → `'`, `quot;` → `"`, thẻ HTML, `\`), **che PII (`mask_pii`) ngay tại nguồn**, ghép title + description, bảo toàn nguyên vẹn 7.600 bài `test` chuẩn (`preserve_test: true`), chỉ loại văn bản lỗi/mâu thuẫn nhãn/trùng lặp/leakage ở tập `train`; chia train/val 90/10 phân tầng | `data/processed/{train,val,test}.csv`, `reports/prepare_stats.json` |
| `validate` | Schema pandera: kiểu cột, nhãn thuộc 4 lớp, độ dài 10-1.000 ký tự (khớp max thực tế 976 ký tự ~ 200 tokens của AG News), không rỗng; mức bảng: đủ lớp, cân bằng (max/min ≤ 3), trùng lặp ≤ 2%, không mâu thuẫn nhãn; leakage train/val/test = 0. Có check FAIL thì pipeline dừng, không train. | `reports/data_quality.md`, `.json` |

Kết quả trên dữ liệu thật: tập `train` bỏ 105 bài mâu thuẫn nhãn, 263 bài trùng và 32 bài trùng test; còn **107.640 train**, **11.960 val**, và giữ nguyên **7.600 test chuẩn**; mọi check PASS.

## 6. Model và champion / challenger

Ba model học trên cùng tập train (107.640 bài) và được chấm trên **toàn bộ tập validation** (`eval.val_sample: null`, 11.960 bài) cùng tập test chuẩn (7.600 bài). RoBERTa và DistilBERT được hậu hiệu chỉnh xác suất bằng **Temperature Scaling** trên tập validation. Stage `select` chọn theo luật trong `params.yaml`:

1. Đủ điều kiện nếu val macro-F1 ≥ 0,80 và p95 độ trễ `batch_size=1` đạt ngân sách phần cứng (`max_latency_p95_ms: 300` trên CPU, `max_latency_p95_ms_cuda: 50` trên GPU; hỗ trợ `rebenchmark_on_select: true`).
2. Trong các model đủ điều kiện, model có val macro-F1 cao nhất là **champion**, model đứng nhì là **challenger** (báo cáo ghi rõ kiểm tra đối xứng `train_rows` và ngữ cảnh thiết bị đo).
3. Champion và challenger được đăng ký vào `agnews-classifier`, alias `@champion` và `@challenger` trỏ đến version tương ứng. API phục vụ champion qua `models/champion.json`; nạp thẳng từ registry bằng `MLFLOW_MODEL_URI=models:/agnews-classifier@champion`; ép một model bằng `MODEL_NAME=baseline`.

Kết quả (train trên Colab GPU T4, 20–22/12/2026; độ trễ đo trên CPU Apple M3 Pro, `batch_size=1`; bảng gốc ở [`reports/model_comparison.md`](reports/model_comparison.md)):

| Model | Vai trò | Val macro-F1 | Test accuracy | Test macro-F1 | ECE | OOD AUROC (cách chấm) | Coverage | Đúng trên phần tự quyết | p95 / tin (CPU) | Train |
|---|---|---|---|---|---|---|---|---|---|---|
| RoBERTa (2 epoch) | **champion** | 0,949 | 0,949 | **0,949** | 0,007 | 0,975 (Mahalanobis) | 95,0% | 95,9% | 39,0 ms | 1.359 s (T4) |
| DistilBERT (2 epoch) | challenger | 0,944 | 0,943 | 0,943 | 0,007 | 0,883 (độ tự tin) | 95,4% | 96,2% | 19,9 ms | 644 s (T4) |
| TF-IDF + LogReg | mốc so sánh | 0,922 | 0,920 | 0,919 | 0,014 | 0,952 (độ tự tin) | 95,0% | 94,0% | 0,3 ms | 76 s (CPU) |

- RoBERTa có val macro-F1 cao nhất và nằm trong ngân sách độ trễ, nên được chọn làm champion theo luật trên.
- RoBERTa bắt được 50/58 văn bản ngoài miền ở ngưỡng phục vụ, nhờ khoảng cách Mahalanobis tới 4 chủ đề. API còn kiểm tra tỉ lệ từ lạ theo từ điển tin tức để chặn chuỗi gõ bừa, nâng lên 51/58 mà không loại nhầm bài test nào. DistilBERT và baseline vẫn dùng độ tự tin lớn nhất. Điểm yếu còn lại là mã nguồn và log: chỉ bắt 2/6 câu.
- **Mức hơn 0,006 F1 không phải do may rủi khi lấy mẫu test:** McNemar trên 7.600 bài cho p = 0,005 (136 bài chỉ RoBERTa đúng, 93 bài chỉ DistilBERT đúng). Mỗi model mới có một seed. Xem [`reports/significance.md`](reports/significance.md).
- **Hai cột OOD và "tự quyết" chưa so ngang được** vì cách chấm khác nhau. Khi cùng chấm bằng độ tự tin ở coverage 95%, RoBERTa đúng 96,6%, DistilBERT 96,3%. Khi cùng dùng Mahalanobis, RoBERTa bắt 88% văn bản ngoài miền, DistilBERT 76%; nhưng nếu cùng dùng độ tự tin thì RoBERTa lại kém hơn (48% so với 53%).
- **Đánh đổi thật ở cấu hình đang chạy:** Mahalanobis bắt văn bản lạ tốt hơn nhưng không lọc tin nằm giữa hai chủ đề, nên phần tự quyết của RoBERTa đúng ít hơn DistilBERT (95,9% so với 96,2%).
- RoBERTa chậm hơn khoảng 2 lần trên CPU. Trên CPU Colab, p95 là 290 ms so với 146 ms: dưới ngân sách chọn champion (300 ms) nhưng vượt mục tiêu 250 ms. Phải đo lại trên máy đích; chưa có load test đồng thời.
- Chi tiết và các giới hạn: [docs/EXPERIMENTS.md, mục 12](docs/EXPERIMENTS.md#12-roberta-và-distilbert-kiểm-định-và-giới-hạn-của-so-sánh).

![Confusion matrix của RoBERTa](reports/figures/confusion_matrix_roberta.png)

Thí nghiệm chọn cấu hình (9 run baseline, log MLflow), learning curve và biểu đồ đánh giá (confusion matrix, reliability, coverage) ở [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md); chạy lại bằng `make experiments` rồi `make figures`.

![Learning curve](reports/figures/learning_curve.png)

Hình chiếu dữ liệu xuống 2 chiều (cho slide phần dữ liệu): `make projection` vẽ `reports/figures/projection_tfidf.png`, `projection_distilbert.png` và hình gộp hai bên `projection_2d.png` (t-SNE trên 1.500 bài test). TF-IDF cho các chủ đề dính thành cụm, chồng lấn nhiều (silhouette 0,040); DistilBERT fine-tune tách rõ hơn nhiều (0,687). Số trên trục chỉ là toạ độ sau phép chiếu nên đã ẩn đi. Hình DistilBERT cần checkpoint trong `models/distilbert` (không có thì chỉ vẽ TF-IDF và ghi lý do vào `reports/projection_summary.json`).

![TF-IDF và DistilBERT chiếu xuống 2 chiều](reports/figures/projection_2d.png)

### Tìm kiếm theo ngữ nghĩa, cụm chủ đề và chủ đề con

- **Semantic search** (`src/docclass/search.py`, `POST /search`): nhập một câu hoặc vài từ khoá, nhận 3 đến 5 bài AG News gần nghĩa nhất trong dữ liệu của hệ thống. Không train lại gì: `make search-index` mã hoá sẵn khoảng 127 nghìn bài (train + val + test đã làm sạch) và lưu vector kèm bài ở `models/search_index/`; mỗi truy vấn chỉ mã hoá câu nhập rồi lấy cosine similarity cao nhất. Encoder mặc định là `all-MiniLM-L6-v2` (chạy được trên CPU); không tải được thì tự dùng TF-IDF + SVD. Chi tiết ở [ARCHITECTURE.md](ARCHITECTURE.md#35-semantic-search).
- **Cụm chủ đề** (`src/docclass/topics.py`, `GET /topics`): `make topics` chạy HDBSCAN trên vector của toàn bộ 127.200 bài, tự tìm 95 cụm và đặt tên bằng từ khoá, ví dụ *sox · red · yankees* hay *oil · prices · crude*. Mỗi kết quả `/search` kèm tên cụm của bài (để trống nếu bài ở xa mọi cụm). Danh sách cụm ở [reports/topics.md](reports/topics.md), chi tiết ở [ARCHITECTURE.md](ARCHITECTURE.md#37-cụm-chủ-đề-hdbscan).

  ![Các cụm HDBSCAN](reports/figures/topics_hdbscan.png)
- **Phân cấp chủ đề lớn → chủ đề con** (`GET /topics/tree`, `GET /topics/{id}/examples`): 4 nhãn AG News là chủ đề lớn, mỗi cụm là chủ đề con của nhãn chiếm nhiều bài nhất trong cụm. Cụm có nhãn chính dưới 70% được đánh dấu "lẫn nhãn" (8 trong 95 cụm). `/demo` có cây chủ đề để mở từng nhánh và xem 5 bài tiêu biểu.
- **Chủ đề con khi Predict** (`POST /topics/assign`): kết quả trên `/demo` hiện dạng *Business › oil · prices · crude*. Chủ đề con là cụm chiếm ít nhất một nửa trong 15 bài gần nghĩa nhất; không đủ thì ghi "không rõ".
- **Feedback chỉ sửa nhãn chính:** trên `/demo`, người dùng chọn lại 1 trong 4 nhãn. API vẫn nhận chủ đề con tuỳ chọn (`sub_label`, `GET/POST /feedback/subtopics`), chỉ để lưu; model vẫn học 4 nhãn.

## 7. Retrain tự động và drift

- **Drift** (`src/docclass/drift.py`, tính trên cửa sổ 500 request gần nhất trong API): PSI độ dài văn bản, Jensen-Shannon divergence phân phối từ, tỉ lệ từ ngoài từ điển, PSI nhãn dự đoán, PSI độ tự tin. `GET /drift` trả `drift_detected` và các chỉ số vượt ngưỡng (`retrain.drift_thresholds`). Prometheus: `docclass_text_drift{metric}`, `docclass_drift_detected`.
- **Trigger** (`src/docclass/scheduler.py`): đủ `min_feedback` (50) nhãn mới thì retrain; có drift và ít nhất `min_feedback_on_drift` (10) nhãn mới thì retrain; có drift nhưng chưa có nhãn thì chỉ cảnh báo, vì retrain không có nhãn mới không sửa được model. Ngoài ra `retrain.yml` chạy lại pipeline mỗi thứ Hai trên GitHub Actions.
- **Retrain** (`src/docclass/retrain.py`): lọc spam trùng lặp, bỏ phiếu đa số (`min_consensus_ratio = 0,67`), chỉ nhận nhãn đã duyệt (`verified=1`), và cách ly mọi feedback trùng tập `test` để giữ tập `test` chuẩn (7.600 mẫu) bất biến tuyệt đối, cùng feedback trùng tập `validation`. DistilBERT hỗ trợ cả `incremental` (Replay đa chiều `label × source × độ dài` + bộ nhớ feedback lịch sử `1x` + `lr = 2e-5` + hiệu chỉnh lại Temperature Scaling) và `from_scratch` (đồng bộ 100% như Baseline). Promote có kiểm soát phương sai theo kích thước `fb_hold` và kiểm tra F1 từng lớp; sau khi promote hệ thống tự tính lại `reference_stats.json` theo dữ liệu mới, đồng bộ `dvc commit`, cập nhật alias `@champion` trên MLflow và hoán đổi nguyên tử `RuntimeBundle` qua `/admin/reload`.

## 8. Giám sát

| Nhóm | Metric | Alert |
|---|---|---|
| Hệ thống | `docclass_api_requests_total`, `docclass_api_request_latency_seconds` (độ trễ cả request) | `AgNewsApiDown`, `HighLatencyP95` (> 250 ms), `HighErrorRate` (> 5%) |
| Model | `docclass_model_inference_seconds{model_name}` (chỉ thời gian model), `docclass_prediction_confidence`, `docclass_predictions_total{label}`, `docclass_ood_total` | `SlowModelInference` (> 200 ms), `HighOutOfDomainRate`, `PredictedLabelShift`, `ConfidenceDrop` |
| Dữ liệu | `docclass_text_drift{metric}`, `docclass_drift_detected` | `DriftDetected`, `TextVocabularyDrift`, `DocumentLengthDrift` |
| Vòng phản hồi | `docclass_feedback_total{kind}`, `docclass_model_reloads_total`, `docclass_model_info` | `HighCorrectionRate` |

Dashboard Grafana có p50/p95/p99 theo endpoint, độ trễ model theo tên model và phần chênh (overhead của service), model đang phục vụ, drift, OOD, feedback.

## 9. Kiểm thử và CI/CD

139 test, coverage khoảng 85%: data quality (pandera bắt dữ liệu lỗi, không leakage), unit test model và luật chọn champion, quality gate cho champion (accuracy, F1 từng lớp, OOD, độ trễ, test hướng, test bất biến, counterfactual), integration test API, retrain (promote / từ chối feedback độc / bỏ qua), DistilBERT (fine-tune, đăng ký pyfunc, nạp từ registry, phục vụ, retrain từ champion), scheduler, thí nghiệm và biểu đồ, semantic search, cụm chủ đề, chủ đề con trong feedback.

GitHub Actions:
- [`ci.yml`](.github/workflows/ci.yml): `lint` (ruff), sau đó `test` (cài torch CPU, `dvc repro` với `params.ci.yaml` và DistilBERT tí hon, pytest + coverage, upload báo cáo), đạt rồi mới tới `docker` (build image, train baseline trong container, smoke test `/predict`, `/explain`, OOD, `/metrics`; đẩy image lên GHCR khi push vào `main`).
- [`retrain.yml`](.github/workflows/retrain.yml): **kiểm tra tái lập** hằng tuần (thứ Hai 02:00 UTC), train lại baseline trên đủ dữ liệu, chọn champion, model validation; bấm tay với `mode=distilbert-cpu` để fine-tune DistilBERT thật trên CPU. Continuous training thật (học từ feedback) chạy trong hệ thống ở `scheduler.py`, xem mục 7.

## 10. AI có trách nhiệm

Xem [docs/RESPONSIBLE_AI.md](docs/RESPONSIBLE_AI.md): bias theo chủ đề và nguồn tin, counterfactual giới tính / quốc gia (`reports/fairness.md` sinh lại ở stage `fairness`), giải thích bằng LIME, che email / số điện thoại / URL / số thẻ trước khi lưu feedback.

## 11. Tài liệu khác

- [docs/PROBLEM_DEFINITION.md](docs/PROBLEM_DEFINITION.md): bối cảnh, use case, yêu cầu, chỉ số thành công 3 cấp, phạm vi và ràng buộc
- [ARCHITECTURE.md](ARCHITECTURE.md): thiết kế, luồng dữ liệu, triển khai, CI/CD, trade-off
- [docs/USER_GUIDE.md](docs/USER_GUIDE.md): triển khai, vận hành, xử lý cảnh báo, kịch bản demo
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): 9 thí nghiệm chọn cấu hình, learning curve, biểu đồ đánh giá và cách đọc
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md): phân bổ thời gian thuyết trình, demo từng bước theo thành viên, phương án dự phòng, câu hỏi hỏi đáp
- [CONTRIBUTING.md](CONTRIBUTING.md): quy trình làm việc nhóm
