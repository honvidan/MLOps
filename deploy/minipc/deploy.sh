#!/usr/bin/env bash
# Cập nhật stack lên commit mới nhất của main (chạy tay, hoặc bởi workflow deploy-minipc.yml trên self-hosted runner).
set -euo pipefail
cd "${APP_DIR:-$(dirname "$0")/../..}"
BRANCH=${BRANCH:-main}

echo "==> git: $(git rev-parse --short HEAD) -> origin/$BRANCH"
git fetch --quiet origin "$BRANCH"
# models/champion.json và reports/ được commit nhưng cũng bị trainer / scheduler ghi lại khi promote model.
# Trạng thái trên máy là thật (model đang phục vụ), nên giữ bản trên máy rồi mới cập nhật code.
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cp -a models/champion.json "$TMP/" 2>/dev/null || true
tar -czf "$TMP/reports.tgz" reports
git checkout -- models/champion.json reports 2>/dev/null || true
git merge --ff-only "origin/$BRANCH"
[ -f "$TMP/champion.json" ] && cp --remove-destination "$TMP/champion.json" models/champion.json
tar -xzf "$TMP/reports.tgz" --overwrite 2>/dev/null || true
echo "    now $(git rev-parse --short HEAD): $(git log -1 --format=%s)"

echo "==> build + up"
docker compose build --pull
docker compose up -d --remove-orphans
bash deploy/minipc/healthcheck.sh
docker image prune -f >/dev/null
