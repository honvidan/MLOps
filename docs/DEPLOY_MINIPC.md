# Triển khai trên mini PC

Hướng dẫn chạy cả stack (API, MLflow, scheduler, Prometheus, Alertmanager, Grafana) 24/7 trên một mini PC ở nhà hoặc ở lab, truy cập từ xa mà không mở port trên router.

## 1. Phần cứng và phân bổ tài nguyên

| | Tối thiểu | Ghi chú |
|---|---|---|
| CPU | 4 nhân x86-64 | Không cần GPU để phục vụ. Train DistilBERT đầy đủ vẫn nên dùng Colab. |
| RAM | 16 GB | Thêm swap 8 GB (setup.sh tự tạo) cho lúc retrain. |
| Ổ cứng | SSD 100 GB | Image khoảng 6 GB, model khoảng 300 MB mỗi version, backup giữ 14 ngày. |
| Hệ điều hành | Ubuntu Server 24.04 LTS | Đặt IP tĩnh (DHCP reservation trên router). |

Giới hạn trong [`docker-compose.prod.yml`](../docker-compose.prod.yml), cộng lại vẫn chừa chỗ cho hệ điều hành vì trainer chỉ chạy lần đầu:

| Service | RAM | CPU | Vai trò |
|---|---|---|---|
| `proxy` (Caddy) | 128 MB | | Cổng vào duy nhất, basic auth cho MLflow |
| `api` | 3 GB | 2 nhân | DistilBERT trên CPU dùng khoảng 1-2 GB |
| `scheduler` | 6 GB | 3 nhân | Retrain incremental khi có drift / đủ feedback |
| `trainer` | 10 GB | 4 nhân | Chạy 1 lần lúc đầu, rồi thoát |
| `mlflow` | 1 GB | 1 nhân | SQLite + artifacts trên volume |
| `prometheus` | 1 GB | 1 nhân | Giữ metric 30 ngày, tối đa 5 GB |
| `grafana` | 512 MB | | Tắt anonymous, đăng nhập bằng mật khẩu trong `.env` |
| `alertmanager` | 128 MB | | |

`api` giới hạn 2 nhân (`OMP_NUM_THREADS=2`) để khi scheduler retrain, API vẫn trả lời kịp.

## 2. Cài đặt (khoảng 15 phút + thời gian tạo model)

Trên mini PC, đăng nhập bằng user thường (có sudo):

```bash
curl -fsSL https://raw.githubusercontent.com/honvidan/MLOps/main/deploy/minipc/setup.sh -o setup.sh
sudo bash setup.sh --tailscale        # bỏ --tailscale nếu chỉ dùng trong mạng nhà hoặc dùng Cloudflare Tunnel
```

[`deploy/minipc/setup.sh`](../deploy/minipc/setup.sh) làm lần lượt (chạy lại được, bước nào xong thì bỏ qua):

1. `apt upgrade`, cài git, make, rsync, jq, Python 3 + venv, bật `unattended-upgrades`, đặt múi giờ `Asia/Ho_Chi_Minh`.
2. Docker Engine + Compose plugin từ repo chính thức của Docker, xoay log container, thêm user vào nhóm `docker`.
3. Swap 8 GB (`/swapfile`), `vm.swappiness=10`.
4. Clone repo vào `/opt/agnews-mlops` (đổi bằng `APP_DIR=...`).
5. Venv `.venv` có `dvc==3.67.1`, `httpx`, `pandas` để chạy `dvc pull` và `make simulate`.
6. Tạo `.env` từ [`.env.example`](../.env.example), sinh ngẫu nhiên `ADMIN_TOKEN`, mật khẩu Grafana, mật khẩu MLflow. Tất cả ghi vào `deploy/minipc/secrets/credentials.txt` (chmod 600, không commit).
7. Cài `agnews-mlops.service` (bật stack khi khởi động) và `agnews-mlops-backup.timer` (backup 03:00 hằng ngày).
8. Bật UFW, chỉ mở SSH (`--no-ufw` để bỏ qua).
9. (`--tailscale`) Cài Tailscale.

Đăng xuất rồi SSH lại để nhóm `docker` có hiệu lực.

## 3. Lần chạy đầu: tạo model cho API

`models/champion.json` có trong git nhưng thư mục model (`models/baseline`, `models/distilbert`) do DVC quản lý nên không có sẵn khi clone. Chọn một trong ba cách:

```bash
cd /opt/agnews-mlops
bash deploy/minipc/first-run.sh --mode baseline   # vài phút: TF-IDF + LogReg trên toàn bộ train (macro-F1 ~0,92)
bash deploy/minipc/first-run.sh --mode cpu        # thêm DistilBERT trên CPU theo params.cpu.yaml, 45-60 phút
bash deploy/minipc/first-run.sh --mode existing   # dùng model đã train ở nơi khác
```

**Khuyến nghị cho demo:** train DistilBERT đầy đủ trên Colab (README mục 4.2), rồi chép kết quả sang mini PC và dùng `--mode existing`:

```bash
# trên laptop, trong thư mục repo đã có models/ từ Colab
rsync -av models/ <user>@<mini-pc>:/opt/agnews-mlops/models/
```

Hoặc nếu nhóm đã cấu hình DVC remote dùng chung (Google Drive, S3): `.venv/bin/dvc pull` rồi `--mode existing`.

Script build image, chạy trainer ở foreground (thấy log), bật `agnews-mlops.service`, rồi chạy [`healthcheck.sh`](../deploy/minipc/healthcheck.sh). Kết quả mong đợi:

```
  [ok]  API /health (200)
  [ok]  Swagger /docs (200)
  [ok]  Grafana /api/health (200)
  [ok]  MLflow chặn khi thiếu mật khẩu (401)
  [ok]  Prometheus /-/ready (200)
```

Từ đây mini PC khởi động lại là stack tự lên: Docker khôi phục container (`restart: unless-stopped`), systemd chạy `docker compose up -d`. Trainer thấy đã có champion nên bỏ qua train.

## 4. Truy cập

Mọi cổng chỉ bind `127.0.0.1`. Ra ngoài qua một trong hai cách, không cần mở port trên router:

| Cổng trên mini PC | Dịch vụ | Đăng nhập |
|---|---|---|
| 8000 | API, Swagger `/docs`, trang demo `/demo` | Không (riêng `/admin/*` cần header `X-Admin-Token`) |
| 3000 | Grafana | `admin` / mật khẩu trong `credentials.txt` |
| 5000 | MLflow UI | basic auth, user `admin` / mật khẩu trong `credentials.txt` |
| 9090, 9093 | Prometheus, Alertmanager | Chỉ trên máy: `ssh -L 9090:localhost:9090 <user>@<mini-pc>` |

### 4.1 Tailscale (khuyến nghị cho nhóm)

```bash
sudo tailscale up --ssh                  # đăng nhập theo link in ra, máy vào tailnet của bạn
bash deploy/minipc/tailscale-serve.sh    # HTTPS cho 3 cổng, giữ qua reboot
```

Các thành viên cài Tailscale trên laptop, đăng nhập cùng tailnet (hoặc được share máy), rồi mở:

- `https://<tên-máy>.<tailnet>.ts.net/docs` (API)
- `https://<tên-máy>.<tailnet>.ts.net:3000` (Grafana)
- `https://<tên-máy>.<tailnet>.ts.net:5000` (MLflow)

Cần bật MagicDNS và HTTPS Certificates trong trang admin Tailscale. Cho giảng viên không cài Tailscale xem API công khai trong buổi demo: `sudo tailscale funnel --bg 8000`, tắt bằng cách chạy lại đúng lệnh đó và thêm `off` ở cuối.

### 4.2 Cloudflare Tunnel (khi có domain)

Xem [`deploy/minipc/cloudflared-config.example.yml`](../deploy/minipc/cloudflared-config.example.yml). Mỗi dịch vụ một subdomain (`api.`, `grafana.`, `mlflow.`). Nên bật thêm Cloudflare Access cho Grafana và MLflow.

### 4.3 Chỉ trong mạng nhà

Đặt `BIND_ADDR=<IP LAN của mini PC>` trong `.env`, mở cổng trên UFW (`sudo ufw allow from 192.168.1.0/24 to any port 8000,3000,5000 proto tcp`), rồi `docker compose up -d`.

## 5. Vận hành hằng ngày

`.env` có `COMPOSE_FILE=docker-compose.yml:docker-compose.prod.yml`, nên các lệnh `docker compose` thường dùng luôn cấu hình production.

```bash
cd /opt/agnews-mlops
docker compose ps                                  # trạng thái
docker compose logs -f api scheduler               # log
docker stats --no-stream                           # RAM / CPU từng container
bash deploy/minipc/healthcheck.sh                  # kiểm tra nhanh
docker compose --profile retrain run --rm retrainer   # retrain tay
sudo systemctl restart agnews-mlops                # khởi động lại stack
source .venv/bin/activate && make simulate         # bắn traffic thử (API ở localhost:8000)
```

Đổi mật khẩu MLflow: `sudo bash deploy/minipc/setup.sh --reset-mlflow-password` rồi `docker compose restart proxy`. Đổi mật khẩu Grafana: sửa trong giao diện Grafana (biến `GRAFANA_PASSWORD` chỉ dùng lần tạo đầu tiên).

Cảnh báo ra Telegram / Slack / email: thêm receiver trong `monitoring/alertmanager.yml` rồi `docker compose restart alertmanager`.

## 6. Backup và khôi phục

[`deploy/minipc/backup.sh`](../deploy/minipc/backup.sh) chạy 03:00 hằng ngày (systemd timer), lưu vào `/var/backups/agnews-mlops/<ngày-giờ>/`, giữ 14 ngày:

| File | Nội dung |
|---|---|
| `mlflow-data.tar.gz` | MLflow tracking + Model Registry (SQLite chụp bằng backup API, không cần dừng) + artifacts |
| `feedback-data.tar.gz` | Feedback người dùng (SQLite, đã che PII) |
| `grafana-data.tar.gz` | User, dashboard sửa tay |
| `app-state.tar.gz` | `models/`, `reports/`, `params*.yaml`, `.env`, `secrets/` |

```bash
sudo systemctl start agnews-mlops-backup      # chạy ngay
systemctl list-timers agnews-mlops-backup     # lần chạy kế tiếp
bash deploy/minipc/restore.sh /var/backups/agnews-mlops/20261221-030000
```

Backup cùng ổ với dữ liệu không cứu được khi hỏng SSD. Đẩy thêm một bản ra NAS / máy khác bằng `BACKUP_RSYNC_TARGET=user@nas:/backup/agnews` (đặt trong `sudo systemctl edit agnews-mlops-backup`, mục `[Service] Environment=...`), hoặc dùng `restic` lên Google Drive / S3. Prometheus không backup mặc định vì metric tạo lại được (`BACKUP_PROMETHEUS=1` để thêm).

## 7. (Tuỳ chọn) Deploy tự động bằng self-hosted runner

Workflow [`.github/workflows/deploy-minipc.yml`](../.github/workflows/deploy-minipc.yml) chạy sau khi `CI/CD` xanh trên `main` (push), gọi [`deploy/minipc/deploy.sh`](../deploy/minipc/deploy.sh): `git pull` (giữ `models/champion.json` và `reports/` của máy vì đó là model đang phục vụ), `docker compose build --pull`, `up -d`, healthcheck.

Cài runner trên mini PC bằng chính user đã chạy setup.sh:

1. GitHub repo → Settings → Actions → Runners → New self-hosted runner → Linux x64, làm theo lệnh tải và `./config.sh`, thêm nhãn `minipc` khi được hỏi (`--labels minipc`).
2. Chạy như service: `sudo ./svc.sh install $USER && sudo ./svc.sh start`.
3. Nếu `APP_DIR` khác `/opt/agnews-mlops`: Settings → Secrets and variables → Actions → Variables, tạo `MINIPC_APP_DIR`.

Runner chỉ cần kết nối ra GitHub, không cần mở port. **Lưu ý bảo mật:** nếu repo public, bất kỳ ai mở pull request đều có thể sửa workflow để chạy lệnh trên runner. Workflow này chỉ nhận `workflow_run` từ push lên `main` của chính repo, nhưng vẫn nên đặt Settings → Actions → General → *Require approval for all external contributors*, hoặc để repo private. Không muốn dùng runner thì deploy tay: `bash deploy/minipc/deploy.sh`.

## 8. Sự cố thường gặp

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| `healthcheck.sh` chờ mãi, API 502 | API chưa có model. `docker compose logs api`: nếu báo thiếu `models/<tên>`, chạy lại `first-run.sh` với `--mode baseline` hoặc chép model vào. |
| `trainer` báo "Đã có champion ... bỏ qua train" nhưng API lỗi | `champion.json` có nhưng thiếu thư mục model, xem dòng trên. |
| Container bị `OOMKilled` (`docker inspect <id> --format '{{.State.OOMKilled}}'`) | Tăng `mem_limit` của service đó trong `docker-compose.prod.yml`, hoặc giảm `retrain.replay_sample` trong `params.cpu.yaml`. |
| `permission denied` khi gọi docker | Chưa đăng xuất / SSH lại sau setup.sh. |
| MLflow trả 401 trong trình duyệt mãi | Sai mật khẩu, xem `deploy/minipc/secrets/credentials.txt`. |
| `docker compose` báo lỗi `!reset` / `!override` | Compose cũ hơn 2.24. setup.sh cài bản mới từ repo Docker; nếu cài tay bằng `apt install docker.io` thì gỡ ra cài lại. |
| Máy nóng / quạt to khi retrain | Bình thường. Giảm `cpus` của scheduler xuống 2, hoặc tăng `retrain.check_interval_s`. |
