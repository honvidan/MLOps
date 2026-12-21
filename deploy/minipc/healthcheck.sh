#!/usr/bin/env bash
# Kiểm tra stack sau khi bật / deploy. Thoát mã khác 0 nếu API không lên trong TIMEOUT giây.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
TIMEOUT=${TIMEOUT:-600}
HOST=${HOST:-127.0.0.1}

printf '==> Chờ API nạp model (tối đa %ss)' "$TIMEOUT"
for _ in $(seq 1 $((TIMEOUT / 5))); do
  health=$(curl -fs "http://$HOST:8000/health" 2>/dev/null)
  if [[ "$health" == *'"model_loaded":true'* ]]; then ok=1; break; fi
  printf '.'; sleep 5
done
echo
if [ "${ok:-0}" != 1 ]; then
  echo "API chưa sẵn sàng. Xem log: docker compose logs --tail 100 trainer api" >&2
  docker compose ps
  exit 1
fi

check() { # tên, url, mã HTTP mong đợi
  code=$(curl -s -o /dev/null -w '%{http_code}' "$2")
  if [ "$code" = "$3" ]; then echo "  [ok]  $1 ($code)"; else echo "  [lỗi] $1: HTTP $code, mong đợi $3"; fail=1; fi
}
check "API /health"                 "http://$HOST:8000/health" 200
check "Swagger /docs"               "http://$HOST:8000/docs" 200
check "Grafana /api/health"         "http://$HOST:3000/api/health" 200
check "MLflow chặn khi thiếu mật khẩu" "http://$HOST:5000/" 401
check "Prometheus /-/ready"         "http://127.0.0.1:9090/-/ready" 200

curl -fs -X POST "http://$HOST:8000/predict" -H 'Content-Type: application/json' \
  -d '{"text":"Manchester United beat Chelsea 2-1 in the Premier League."}' | head -c 300; echo
docker compose ps --format 'table {{.Service}}\t{{.Status}}'
exit "${fail:-0}"
