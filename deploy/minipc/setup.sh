#!/usr/bin/env bash
# Cài đặt mini PC (Ubuntu Server 24.04, 4 nhân, 16 GB RAM, không GPU) để chạy stack AG News MLOps 24/7.
# Chạy lại nhiều lần được (idempotent): bước nào đã làm thì bỏ qua.
#
#   curl -fsSL https://raw.githubusercontent.com/honvidan/MLOps/main/deploy/minipc/setup.sh -o setup.sh
#   sudo bash setup.sh                       # cài đặt đầy đủ
#   sudo bash setup.sh --tailscale           # cài thêm Tailscale
#   sudo bash setup.sh --no-ufw              # không bật firewall
#   sudo bash setup.sh --reset-mlflow-password
#
# Biến môi trường tuỳ chọn: APP_DIR (mặc định /opt/agnews-mlops), REPO_URL, BRANCH (mặc định main),
# SWAP_GB (mặc định 8), APP_USER (mặc định người gọi sudo), TZ_NAME (mặc định Asia/Ho_Chi_Minh).
set -euo pipefail

APP_DIR=${APP_DIR:-/opt/agnews-mlops}
REPO_URL=${REPO_URL:-https://github.com/honvidan/MLOps.git}
BRANCH=${BRANCH:-main}
SWAP_GB=${SWAP_GB:-8}
APP_USER=${APP_USER:-${SUDO_USER:-}}
TZ_NAME=${TZ_NAME:-Asia/Ho_Chi_Minh}
WITH_TAILSCALE=0
WITH_UFW=1
RESET_MLFLOW=0

for arg in "$@"; do
  case "$arg" in
    --tailscale) WITH_TAILSCALE=1 ;;
    --no-ufw) WITH_UFW=0 ;;
    --reset-mlflow-password) RESET_MLFLOW=1 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "Tham số không hợp lệ: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[!] %s\033[0m\n' "$*" >&2; }
as_user() { sudo -u "$APP_USER" -H "$@"; }

[ "$(id -u)" -eq 0 ] || { echo "Chạy bằng sudo: sudo bash $0" >&2; exit 1; }
[ -n "$APP_USER" ] && [ "$APP_USER" != root ] || { echo "Đặt APP_USER=<user thường> hoặc chạy qua sudo từ user thường." >&2; exit 1; }
. /etc/os-release
[ "${ID:-}" = ubuntu ] || warn "Script viết cho Ubuntu 24.04, đang chạy trên ${PRETTY_NAME:-?}."

# ---------------------------------------------------------------- 1. Gói hệ thống
log "1/9 Cập nhật hệ thống và cài gói cơ bản"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get upgrade -yq
apt-get install -yq ca-certificates curl gnupg git make rsync jq htop openssl \
  python3 python3-venv python3-pip unattended-upgrades
timedatectl set-timezone "$TZ_NAME" || true
dpkg-reconfigure -f noninteractive unattended-upgrades || true

# ---------------------------------------------------------------- 2. Docker
log "2/9 Docker Engine + Compose plugin (repo chính thức của Docker)"
if ! command -v docker >/dev/null || ! docker compose version >/dev/null 2>&1; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -q
  apt-get install -yq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
if [ ! -f /etc/docker/daemon.json ]; then
  # Xoay log mặc định + giữ container chạy khi restart dockerd
  cat > /etc/docker/daemon.json <<'JSON'
{
  "log-driver": "json-file",
  "log-opts": {"max-size": "10m", "max-file": "3"},
  "live-restore": true
}
JSON
fi
systemctl enable --now docker
systemctl restart docker
usermod -aG docker "$APP_USER"
docker compose version

# ---------------------------------------------------------------- 3. Swap
log "3/9 Swap ${SWAP_GB} GB (dự phòng khi retrain DistilBERT)"
CUR_SWAP_MB=$(free -m | awk '/^Swap:/{print $2}')
if [ "$CUR_SWAP_MB" -lt $(( SWAP_GB * 1000 )) ] && [ ! -f /swapfile ]; then
  # Ubuntu Server thường đã có /swap.img nhỏ; thêm /swapfile cho đủ
  fallocate -l "${SWAP_GB}G" /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
cat > /etc/sysctl.d/99-agnews-mlops.conf <<'EOF'
vm.swappiness=10
EOF
sysctl --system >/dev/null
free -h

# ---------------------------------------------------------------- 4. Mã nguồn
log "4/9 Lấy mã nguồn vào ${APP_DIR}"
if [ ! -d "$APP_DIR/.git" ]; then
  install -d -o "$APP_USER" -g "$APP_USER" "$APP_DIR"
  as_user git clone --branch "$BRANCH" "$REPO_URL" "$APP_DIR"
else
  as_user git -C "$APP_DIR" pull --ff-only || warn "git pull thất bại (có thay đổi cục bộ?), giữ nguyên bản hiện tại."
fi
cd "$APP_DIR"

# ---------------------------------------------------------------- 5. Python trên host (dvc, make simulate)
log "5/9 Python venv cho dvc + script mô phỏng traffic"
if [ ! -x "$APP_DIR/.venv/bin/python" ]; then
  as_user python3 -m venv "$APP_DIR/.venv"
fi
as_user "$APP_DIR/.venv/bin/pip" install -q --upgrade pip
as_user "$APP_DIR/.venv/bin/pip" install -q "dvc==3.67.1" httpx pandas pyyaml numpy

# ---------------------------------------------------------------- 6. .env + mật khẩu
log "6/9 Sinh .env và mật khẩu"
SECRETS="$APP_DIR/deploy/minipc/secrets"
install -d -m 700 -o "$APP_USER" -g "$APP_USER" "$SECRETS"
rand() { openssl rand -base64 48 | tr -dc 'A-Za-z0-9' | head -c "$1"; }
if [ ! -f "$APP_DIR/.env" ]; then
  cp "$APP_DIR/.env.example" "$APP_DIR/.env"
  ADMIN_TOKEN=$(rand 40); GRAFANA_PASSWORD=$(rand 20)
  sed -i "s/^ADMIN_TOKEN=.*/ADMIN_TOKEN=${ADMIN_TOKEN}/; s/^GRAFANA_PASSWORD=.*/GRAFANA_PASSWORD=${GRAFANA_PASSWORD}/" "$APP_DIR/.env"
  {
    echo "ADMIN_TOKEN=${ADMIN_TOKEN}"
    echo "GRAFANA (user admin)=${GRAFANA_PASSWORD}"
  } >> "$SECRETS/credentials.txt"
  RESET_MLFLOW=1
fi
chown "$APP_USER:$APP_USER" "$APP_DIR/.env"; chmod 600 "$APP_DIR/.env"
if [ "$RESET_MLFLOW" = 1 ] || [ ! -f "$SECRETS/mlflow_users.caddy" ]; then
  MLFLOW_USER=$(grep -E '^MLFLOW_UI_USER=' "$APP_DIR/.env" | cut -d= -f2); MLFLOW_USER=${MLFLOW_USER:-admin}
  MLFLOW_PASSWORD=$(rand 20)
  docker pull -q caddy:2.10-alpine >/dev/null
  HASH=$(docker run --rm caddy:2.10-alpine caddy hash-password --plaintext "$MLFLOW_PASSWORD" | tail -n1)
  printf '%s %s\n' "$MLFLOW_USER" "$HASH" > "$SECRETS/mlflow_users.caddy"
  sed -i '/^MLFLOW UI/d' "$SECRETS/credentials.txt" 2>/dev/null || true
  echo "MLFLOW UI (user ${MLFLOW_USER})=${MLFLOW_PASSWORD}" >> "$SECRETS/credentials.txt"
fi
chown -R "$APP_USER:$APP_USER" "$SECRETS"; chmod 600 "$SECRETS"/*

# ---------------------------------------------------------------- 7. systemd: tự lên khi khởi động + backup hằng ngày
log "7/9 systemd service + backup timer"
sed "s#@APP_DIR@#${APP_DIR}#g; s#@APP_USER@#${APP_USER}#g" deploy/minipc/systemd/agnews-mlops.service \
  > /etc/systemd/system/agnews-mlops.service
sed "s#@APP_DIR@#${APP_DIR}#g" deploy/minipc/systemd/agnews-mlops-backup.service \
  > /etc/systemd/system/agnews-mlops-backup.service
cp deploy/minipc/systemd/agnews-mlops-backup.timer /etc/systemd/system/
install -d -o "$APP_USER" -g "$APP_USER" /var/backups/agnews-mlops
systemctl daemon-reload
systemctl enable agnews-mlops.service agnews-mlops-backup.timer
systemctl start agnews-mlops-backup.timer
# Chưa start agnews-mlops.service: lần đầu cần chọn cách có model (first-run.sh).

# ---------------------------------------------------------------- 8. Firewall
if [ "$WITH_UFW" = 1 ]; then
  log "8/9 UFW: chỉ mở SSH (các cổng stack đều bind 127.0.0.1)"
  apt-get install -yq ufw
  ufw allow OpenSSH
  ufw --force enable
  ufw status verbose
else
  log "8/9 Bỏ qua UFW (--no-ufw)"
fi

# ---------------------------------------------------------------- 9. Tailscale (tuỳ chọn)
if [ "$WITH_TAILSCALE" = 1 ]; then
  log "9/9 Tailscale"
  command -v tailscale >/dev/null || curl -fsSL https://tailscale.com/install.sh | sh
  ufw status >/dev/null 2>&1 && ufw allow in on tailscale0 || true
  echo "Chạy: sudo tailscale up --ssh   rồi   bash ${APP_DIR}/deploy/minipc/tailscale-serve.sh"
else
  log "9/9 Bỏ qua Tailscale (thêm --tailscale nếu cần truy cập từ xa)"
fi

cat <<EOF

Xong phần máy. Mật khẩu nằm ở ${SECRETS}/credentials.txt (chmod 600).
Bước tiếp theo (đăng xuất rồi SSH lại để nhóm docker có hiệu lực):

  cd ${APP_DIR}
  bash deploy/minipc/first-run.sh --mode baseline     # vài phút, chỉ TF-IDF + LogReg
  bash deploy/minipc/first-run.sh --mode cpu          # train DistilBERT trên CPU (params.cpu.yaml)
  bash deploy/minipc/first-run.sh --mode existing     # đã chép models/ train trên Colab vào ${APP_DIR}/models

Chi tiết: docs/DEPLOY_MINIPC.md
EOF
