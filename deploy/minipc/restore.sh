#!/usr/bin/env bash
# Khôi phục từ 1 bản backup.sh:  bash deploy/minipc/restore.sh /var/backups/agnews-mlops/20261221-030000
# Dừng stack, ghi đè volume + models/ + reports/ + .env, rồi bật lại.
set -euo pipefail
SRC=${1:?Cần đường dẫn thư mục backup}
cd "$(dirname "$0")/../.."
PROJECT=$(docker compose config --format json | python3 -c 'import json,sys; print(json.load(sys.stdin)["name"])')
read -r -p "Ghi đè dữ liệu hiện tại bằng $SRC? [y/N] " ans; [ "$ans" = y ] || exit 1

docker compose down
for f in "$SRC"/*-data.tar.gz; do
  name=$(basename "$f" .tar.gz); vol="${PROJECT}_${name}"
  docker volume create "$vol" >/dev/null
  docker run --rm -v "$vol":/v -v "$SRC":/in:ro alpine:3.22 sh -c \
    "find /v -mindepth 1 -delete && tar -C /v -xzf /in/$name.tar.gz && \
     for db in /v/mlflow.db.bak /v/feedback.db.bak; do [ -f \$db ] && cp \$db \${db%.bak}; done; true"
  echo "  đã khôi phục $vol"
done
tar -xzf "$SRC/app-state.tar.gz"
echo "Commit lúc backup: $(cat "$SRC/git-commit.txt" 2>/dev/null)"
docker compose up -d
bash deploy/minipc/healthcheck.sh
