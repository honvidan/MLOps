#!/bin/sh
# Chạy đúng các stage của dvc.yaml theo thứ tự (dùng trong container, nơi không có git để chạy `dvc repro`).
#   FORCE_TRAIN=1        train lại dù đã có models/champion.json
#   SKIP_DISTILBERT=1    chỉ train baseline (demo nhanh)
#   DISTILBERT_ARGS="--train-sample 2000"   ghi đè params.yaml cho DistilBERT
set -e
if [ -f "${MODELS_DIR:-/app/models}/champion.json" ] && [ "${FORCE_TRAIN:-0}" != "1" ]; then
  echo "Đã có champion, bỏ qua train (đặt FORCE_TRAIN=1 để train lại)."
  exit 0
fi
python -m docclass.data download
python -m docclass.data prepare
python -m docclass.validation
python -m docclass.train_baseline ${BASELINE_ARGS}
if [ "${SKIP_DISTILBERT:-0}" != "1" ]; then
  python -m docclass.train_distilbert ${DISTILBERT_ARGS}
fi
python -m docclass.champion
python -m docclass.fairness
