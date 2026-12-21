#!/usr/bin/env bash
# Đưa 3 cổng của proxy lên tailnet qua HTTPS (chứng chỉ do Tailscale cấp). Chỉ máy trong tailnet truy cập được.
#   https://<tên-máy>.<tailnet>.ts.net/        -> API (Swagger: /docs, demo: /demo)
#   https://<tên-máy>.<tailnet>.ts.net:3000/   -> Grafana
#   https://<tên-máy>.<tailnet>.ts.net:5000/   -> MLflow (basic auth)
# Cấu hình --bg được giữ qua reboot. Gỡ: sudo tailscale serve reset
# Demo công khai cho giảng viên không có Tailscale: sudo tailscale funnel --bg 8000  (Funnel chỉ dùng cổng 443/8443/10000)
set -euo pipefail
sudo tailscale serve --bg --https=443  http://127.0.0.1:8000
sudo tailscale serve --bg --https=3000 http://127.0.0.1:3000
sudo tailscale serve --bg --https=5000 http://127.0.0.1:5000
tailscale serve status
