#!/usr/bin/env bash
# Lần chạy đầu trên mini PC: build image, tạo model cho API, rồi bật stack qua systemd.
# Chạy bằng user thường (đã ở nhóm docker) sau khi `sudo bash deploy/minipc/setup.sh` xong.
#
#   bash deploy/minipc/first-run.sh --mode baseline   # chỉ TF-IDF + LogReg, vài phút
#   bash deploy/minipc/first-run.sh --mode cpu        # thêm DistilBERT train trên CPU theo params.cpu.yaml (~45-60 phút)
#   bash deploy/minipc/first-run.sh --mode existing   # đã có models/ (chép từ Colab / laptop, hoặc `dvc pull`)
#
# Vì sao cần bước này: models/champion.json được commit vào git nhưng thư mục model (models/baseline,
# models/distilbert) do DVC quản lý nên không có sẵn khi clone. Nếu cứ `docker compose up`, trainer thấy
# champion.json và bỏ qua train, API sẽ không có model để nạp.
set -euo pipefail
cd "$(dirname "$0")/../.."

MODE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE=${2:-}; shift 2 ;;
    --mode=*) MODE=${1#*=}; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Tham số không hợp lệ: $1" >&2; exit 2 ;;
  esac
done
case "$MODE" in baseline|cpu|existing) ;; *) echo "Cần --mode baseline|cpu|existing" >&2; exit 2 ;; esac

[ -f .env ] || { echo "Chưa có .env, chạy setup.sh trước." >&2; exit 1; }
[ -f deploy/minipc/secrets/mlflow_users.caddy ] || { echo "Thiếu deploy/minipc/secrets/mlflow_users.caddy, chạy setup.sh trước." >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Không gọi được Docker. Đăng xuất rồi SSH lại để nhóm docker có hiệu lực." >&2; exit 1; }

echo "==> Build image (lần đầu tải torch CPU + thư viện, khoảng 5-10 phút)"
docker compose build

case "$MODE" in
  baseline)
    echo "==> Train baseline (TF-IDF + LogReg) trên toàn bộ train"
    docker compose run --rm -e FORCE_TRAIN=1 -e SKIP_DISTILBERT=1 -e PARAMS_FILE=/app/params.yaml trainer
    ;;
  cpu)
    echo "==> Train baseline + DistilBERT trên CPU (params.cpu.yaml, 8.000 bài). Có thể mất 45-60 phút."
    docker compose run --rm -e FORCE_TRAIN=1 -e PARAMS_FILE=/app/params.cpu.yaml trainer
    ;;
  existing)
    champ=$(python3 -c 'import json; print(json.load(open("models/champion.json"))["champion"])' 2>/dev/null || true)
    [ -n "$champ" ] && [ -d "models/$champ" ] || {
      echo "models/champion.json trỏ tới '${champ:-?}' nhưng không có thư mục models/${champ:-?}." >&2
      echo "Chép model từ máy đã train:  rsync -av models/ <user>@<mini-pc>:$(pwd)/models/" >&2
      echo "hoặc cấu hình DVC remote rồi:  .venv/bin/dvc pull" >&2
      exit 1
    }
    echo "==> Dùng model có sẵn: champion = $champ"
    ;;
esac

echo "==> Bật stack (systemd agnews-mlops.service)"
if systemctl list-unit-files agnews-mlops.service >/dev/null 2>&1; then
  sudo systemctl start agnews-mlops.service
else
  docker compose up -d --remove-orphans
fi

bash deploy/minipc/healthcheck.sh
