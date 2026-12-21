#!/usr/bin/env bash
# Backup dữ liệu trạng thái của stack (chạy hằng ngày bởi agnews-mlops-backup.timer, hoặc chạy tay).
#   - MLflow (SQLite tracking + registry, artifacts)  - feedback SQLite (đã che PII)
#   - Grafana (người dùng, dashboard sửa tay)          - models/, reports/, params, .env, secrets/
# Prometheus không backup mặc định (metric tạo lại được); BACKUP_PROMETHEUS=1 để thêm.
# SQLite được chụp bằng sqlite3 backup API nên không cần dừng stack.
#
# Biến: BACKUP_DIR (mặc định /var/backups/agnews-mlops), KEEP_DAYS (14),
#       BACKUP_RSYNC_TARGET (vd. user@nas:/backup/agnews) để đẩy thêm 1 bản ra máy khác.
set -euo pipefail
cd "$(dirname "$0")/../.."
APP_DIR=$(pwd)
BACKUP_DIR=${BACKUP_DIR:-/var/backups/agnews-mlops}
KEEP_DAYS=${KEEP_DAYS:-14}
PROJECT=$(docker compose config --format json | python3 -c 'import json,sys; print(json.load(sys.stdin)["name"])')
STAMP=$(date +%Y%m%d-%H%M%S)
OUT="$BACKUP_DIR/$STAMP"
mkdir -p "$OUT"

snapshot_sqlite() { # service, đường dẫn db trong container
  docker compose exec -T "$1" python -c "
import sqlite3, sys, os
src = sys.argv[1]
if os.path.exists(src):
    dst = sqlite3.connect(src + '.bak'); sqlite3.connect(src).backup(dst); dst.close()
" "$2" || echo "  (bỏ qua snapshot $2: service $1 không chạy, dùng bản trên đĩa)"
}

echo "==> Snapshot SQLite"
snapshot_sqlite mlflow /mlflow/mlflow.db
snapshot_sqlite api /app/data/feedback/feedback.db

backup_volume() { # tên volume ngắn
  local vol="${PROJECT}_$1"
  docker volume inspect "$vol" >/dev/null 2>&1 || { echo "  (không có volume $vol)"; return 0; }
  docker run --rm -v "$vol":/v:ro -v "$OUT":/out alpine:3.22 \
    tar -C /v --exclude='./mlflow.db' --exclude='./feedback.db' -czf "/out/$1.tar.gz" .
  echo "  $1.tar.gz $(du -h "$OUT/$1.tar.gz" | cut -f1)"
}
echo "==> Volume"
backup_volume mlflow-data
backup_volume feedback-data
backup_volume grafana-data
[ "${BACKUP_PROMETHEUS:-0}" = 1 ] && backup_volume prometheus-data

echo "==> models/, reports/, cấu hình"
tar -C "$APP_DIR" -czf "$OUT/app-state.tar.gz" models reports .env deploy/minipc/secrets params.yaml params.cpu.yaml
git -c safe.directory="$APP_DIR" -C "$APP_DIR" rev-parse HEAD > "$OUT/git-commit.txt"
chmod -R go-rwx "$OUT"
echo "  $(du -sh "$OUT" | cut -f1) tại $OUT"

find "$BACKUP_DIR" -mindepth 1 -maxdepth 1 -type d -mtime +"$KEEP_DAYS" -exec rm -rf {} +

if [ -n "${BACKUP_RSYNC_TARGET:-}" ]; then
  echo "==> Đẩy ra $BACKUP_RSYNC_TARGET"
  rsync -a --delete "$BACKUP_DIR/" "$BACKUP_RSYNC_TARGET/"
fi
