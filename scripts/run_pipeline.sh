#!/bin/sh
# Chạy đúng các stage của dvc.yaml theo thứ tự (dùng trong container, nơi không có git để chạy `dvc repro`).
#   FORCE_TRAIN=1        train lại dù đã có @champion trong MLflow Registry hoặc model champion trên đĩa
#   SKIP_DISTILBERT=1    chỉ train baseline (demo nhanh)
#   DISTILBERT_ARGS="--train-sample 8000"   ghi đè params.yaml cho DistilBERT
#   TRAIN_ROBERTA=1      train thêm RoBERTa (rất chậm nếu không có GPU); ROBERTA_ARGS="--pretrained DIR" để dùng model sẵn
set -e
if [ "${FORCE_TRAIN:-0}" != "1" ]; then
  HAS_REGISTRY_CHAMPION=$(python - <<'PY'
import os
try:
    import mlflow
    uri = os.getenv("MLFLOW_TRACKING_URI")
    reg = os.getenv("REGISTERED_MODEL_NAME", "agnews-classifier")
    if uri:
        mlflow.set_tracking_uri(uri)
        mv = mlflow.MlflowClient().get_model_version_by_alias(reg, "champion")
        print("1" if mv else "0")
    else:
        print("0")
except Exception:
    print("0")
PY
)
  # champion.json được commit nhưng file model thì không, nên phải kiểm tra model thật sự có trên đĩa
  HAS_LOCAL_CHAMPION=$(python - <<'PY'
from docclass.model_io import is_trained, read_champion
info = read_champion()
print("1" if info and is_trained(info["champion"]) else "0")
PY
)
  if [ "${HAS_REGISTRY_CHAMPION}" = "1" ] || [ "${HAS_LOCAL_CHAMPION}" = "1" ]; then
    echo "Đã có champion (MLflow Registry hoặc local), bỏ qua train để bảo toàn kết quả Continuous Training (đặt FORCE_TRAIN=1 để train lại)."
    exit 0
  fi
fi
python -m docclass.data download
python -m docclass.data prepare
python -m docclass.validation
python -m docclass.train_baseline ${BASELINE_ARGS}
if [ "${SKIP_DISTILBERT:-0}" != "1" ]; then
  python -m docclass.train_distilbert ${DISTILBERT_ARGS}
fi
if [ "${TRAIN_ROBERTA:-0}" = "1" ]; then
  python -m docclass.train_roberta ${ROBERTA_ARGS}
fi
python -m docclass.champion
python -m docclass.fairness
