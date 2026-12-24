PY ?= python
export PYTHONPATH := src:.
export MLFLOW_DISABLE_AGENT_HINT := 1
MLFLOW_URI ?= sqlite:///mlflow.db
export MLFLOW_TRACKING_URI ?= $(MLFLOW_URI)

.PHONY: help install install-cpu-torch setup repro data validate train-baseline train-distilbert train-roberta select fairness \
        experiments figures projection search-index topics tiny-distilbert ci-pipeline retrain schedule test test-fast lint serve mlflow-ui up up-fast down logs \
        simulate simulate-ood simulate-drift simulate-feedback dashboard

help:                ## Liệt kê các lệnh
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/\t/'

install:             ## Cài dependency (dev, gồm torch + transformers + dvc)
	$(PY) -m pip install -r requirements-dev.txt

install-cpu-torch:   ## Linux không GPU: cài torch bản CPU trước cho nhẹ
	$(PY) -m pip install torch --index-url https://download.pytorch.org/whl/cpu

setup:               ## git init + kiểm tra DVC (chạy 1 lần sau khi giải nén)
	git rev-parse --git-dir >/dev/null 2>&1 || git init
	dvc doctor | head -5

# ---- DVC pipeline (dvc.yaml) ----
repro:               ## Chạy toàn bộ pipeline, chỉ stage nào có thay đổi (DistilBERT trên CPU khoảng 30 phút)
	dvc repro

data:                ## download + prepare
	dvc repro prepare

validate:            ## Kiểm tra chất lượng dữ liệu (pandera) -> reports/data_quality.md
	dvc repro validate

train-baseline:      ## TF-IDF + LogReg
	dvc repro train_baseline

train-distilbert:    ## DistilBERT (tham số ở params.yaml, mục distilbert)
	dvc repro train_distilbert

train-roberta:       ## RoBERTa (mục roberta), cần GPU; có model sẵn thì: python -m docclass.train_roberta --pretrained DIR
	dvc repro train_roberta

select:              ## Champion / challenger + MLflow Model Registry
	dvc repro select

fairness:            ## Báo cáo bias -> reports/fairness.md
	dvc repro fairness

experiments:         ## 9 cấu hình baseline + learning curve, log MLflow -> reports/experiments.md
	$(PY) -m docclass.experiments

figures:             ## Biểu đồ đánh giá -> reports/figures/*.png
	$(PY) -m docclass.figures

projection:          ## Hình chiếu 2D TF-IDF và DistilBERT (t-SNE) -> reports/figures/projection_*.png
	$(PY) -m docclass.projection

search-index:        ## Chỉ mục vector cho semantic search -> models/search_index (MiniLM, không có thì TF-IDF)
	$(PY) -m docclass.search build

topics:              ## Phân cụm kho bài (HDBSCAN), đặt tên cụm cho /search -> reports/topics.md (sau search-index, khoảng 15 phút)
	$(PY) -m docclass.topics

tiny-distilbert:     ## Checkpoint DistilBERT tí hon để chạy thử pipeline không cần tải model
	$(PY) scripts/make_tiny_distilbert.py --out .cache/tiny-distilbert

ci-pipeline:          ## Pipeline nhanh như CI (20k bài, DistilBERT tí hon), không cần git/DVC
	$(PY) -m docclass.data download && $(PY) -m docclass.data prepare && $(PY) -m docclass.validation
	$(PY) scripts/make_tiny_distilbert.py --out .cache/tiny-distilbert
	$(PY) -m docclass.train_baseline --sample 20000
	$(PY) -m docclass.train_distilbert --checkpoint .cache/tiny-distilbert --train-sample 4000 --lr 5e-4 --epochs 2 --batch-size 32
	$(PY) -m docclass.champion && $(PY) -m docclass.fairness

# ---- Continuous training ----
retrain:             ## Retrain champion với feedback, chỉ thay nếu không kém hơn (dung sai 0,002 F1)
	$(PY) -m docclass.retrain --reload-url http://localhost:8000/admin/reload

schedule:            ## Scheduler tự retrain theo drift / feedback (API phải đang chạy)
	$(PY) -m docclass.scheduler --api-url http://localhost:8000

# ---- Test & chất lượng code ----
test:                ## Toàn bộ test + coverage
	$(PY) -m pytest --cov=src/docclass --cov=api --cov-report=term-missing

test-fast:           ## Bỏ qua test chậm (train/fine-tune)
	$(PY) -m pytest -m "not slow"

lint:
	ruff check .

# ---- Chạy service ----
serve:               ## API local (http://localhost:8000/docs, demo: /demo)
	uvicorn api.main:app --reload --port 8000

mlflow-ui:           ## MLflow UI local (http://localhost:5000)
	mlflow ui --backend-store-uri $(MLFLOW_URI) --port 5000

up:                  ## Toàn bộ stack bằng Docker Compose
	docker compose up -d --build

up-fast:             ## Stack, chỉ train baseline (demo nhanh)
	SKIP_DISTILBERT=1 docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api scheduler

simulate:            ## Traffic bình thường
	$(PY) scripts/simulate_traffic.py --n 300

simulate-ood:        ## Văn bản ngoài miền -> HighOutOfDomainRate
	$(PY) scripts/simulate_traffic.py --n 300 --mode ood

simulate-drift:      ## Lệch phân phối -> DriftDetected
	$(PY) scripts/simulate_traffic.py --n 400 --mode drift

simulate-feedback:   ## Gửi kèm feedback sửa nhãn -> scheduler retrain
	$(PY) scripts/simulate_traffic.py --n 600 --feedback 1.0

dashboard:           ## Sinh lại Grafana dashboard JSON
	$(PY) scripts/build_dashboard.py
