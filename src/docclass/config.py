"""Cấu hình chung: đường dẫn, nhãn, routing, ngưỡng OOD, MLflow. Siêu tham số nằm ở params.yaml."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("DOCCLASS_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEEDBACK_DB = Path(os.getenv("FEEDBACK_DB", DATA_DIR / "feedback" / "feedback.db"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))
PARAMS_FILE = Path(os.getenv("PARAMS_FILE", ROOT / "params.yaml"))
# Trong MODELS_DIR: baseline/ (TF-IDF + LogReg), distilbert/ và roberta/ (HF checkpoint),
# champion.json (model đang phục vụ), reference_stats.json (mốc so drift), archive/ (bản cũ sau retrain)


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "agnews-classification")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "agnews-classifier")

RANDOM_STATE = 42

# ---- AG News ----
AG_NEWS_URLS = {
    "train": os.getenv("AG_NEWS_TRAIN_URL",
                       "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"),
    "test": os.getenv("AG_NEWS_TEST_URL",
                      "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"),
}
# Nhãn gốc trong file csv là 1..4
LABELS = ["World", "Sports", "Business", "Sci/Tech"]

# Routing: nhãn -> bộ phận / hàng đợi xử lý
ROUTING = {
    "World": "international-desk",
    "Sports": "sports-desk",
    "Business": "business-desk",
    "Sci/Tech": "tech-desk",
    "unknown": "human-review",
}

UNKNOWN_LABEL = "unknown"
MODEL_NAMES = ("baseline", "distilbert", "roberta")
# Ngưỡng mặc định nếu metadata chưa có (train sẽ tự chọn ngưỡng trên tập validation)
DEFAULT_OOD_THRESHOLD = float(os.getenv("OOD_THRESHOLD", 0.5))
# Văn bản có tỉ lệ từ ngoài từ điển cao hơn mức này cũng bị coi là ngoài miền
MAX_OOV_RATIO = float(os.getenv("MAX_OOV_RATIO", 0.75))
# Tỉ lệ văn bản trong miền (validation) được giữ lại khi chọn ngưỡng OOD
OOD_TARGET_COVERAGE = float(os.getenv("OOD_TARGET_COVERAGE", 0.95))

MIN_TEXT_CHARS = 3
MAX_TEXT_CHARS = 20_000
