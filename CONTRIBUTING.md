# CONTRIBUTING

## 1. Thành viên và vai trò

> Điền tên thành viên thật. Phân công dưới đây là gợi ý theo khối việc; mỗi người nên có commit ở phần mình phụ trách.

| Thành viên | Vai trò | Phụ trách chính | Thư mục/file |
|---|---|---|---|
| _Thành viên 1_ | Data Engineer | Ingestion AG News, làm sạch văn bản, che PII, data quality checks, EDA | `src/docclass/data.py`, `text.py`, `validation.py`, `tests/test_data_quality.py`, `tests/test_text.py`, `notebooks/` |
| _Thành viên 2_ | ML Engineer | TF-IDF baseline, phân cấp, DistilBERT, MLflow, đánh giá, ngưỡng OOD | `models.py`, `train.py`, `transformer.py`, `evaluate.py`, `ood.py`, `tests/test_model_validation.py` |
| _Thành viên 3_ | MLOps / Backend | FastAPI, feedback + retrain, Docker, Compose, CI/CD | `api/`, `feedback.py`, `retrain.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/` |
| _Thành viên 4_ | Monitoring & Responsible AI | Prometheus, Grafana, alert, text drift, LIME, fairness, tài liệu | `monitoring/`, `drift.py`, `explain.py`, `fairness.py`, `docs/` |

Nhóm 3 người: gộp vai trò 4 vào 2 và 3.

## 2. Kế hoạch 4 tuần

| Tuần | Mục tiêu | Đầu ra |
|---|---|---|
| 1 | EDA, pipeline dữ liệu, baseline TF-IDF, MLflow | Notebook EDA, data checks pass, LogReg baseline trên MLflow |
| 2 | So sánh model (SVM, NB, phân cấp, DistilBERT trên Colab), OOD, FastAPI, Docker | Bảng so sánh accuracy/latency, API chạy trong Docker |
| 3 | Prometheus/Grafana, text drift, feedback + retrain, test, GitHub Actions | Dashboard, alert, luồng retrain, CI xanh |
| 4 | LIME, fairness, tài liệu, slide, kịch bản demo | Báo cáo fairness, README hoàn chỉnh, slide, demo |

## 3. Quy trình Git

- Nhánh chính: `main` (luôn chạy được, được bảo vệ), `develop` (tích hợp).
- Nhánh tính năng: `feature/<mô-tả>`, `fix/<mô-tả>`, `docs/<mô-tả>`. Ví dụ `feature/lime-explain`.
- Mở Pull Request vào `develop`, cần ít nhất 1 người review và CI xanh mới merge.
- Cuối mỗi tuần merge `develop` → `main`.

### Commit message (Conventional Commits)

```
<type>(<scope>): <mô tả ngắn>

feat(api): add /feedback endpoint with PII masking
feat(model): fine-tune DistilBERT with fp16 on GPU
fix(ood): choose threshold on validation set
test(retrain): reject poisoned feedback
docs(readme): add demo scenario
ci: cache AG News dataset
```

`type`: `feat`, `fix`, `test`, `docs`, `refactor`, `ci`, `chore`, `perf`.

## 4. Thiết lập môi trường dev

```bash
python -m venv .venv && source .venv/bin/activate
make install
make ci-pipeline && make test && make lint   # hoặc dvc repro với params.yaml
```

## 5. Quy tắc code

- Theo `ruff` (cấu hình trong `pyproject.toml`), dòng tối đa 120 ký tự.
- Logic dùng chung cho train và serving đặt trong `src/docclass/` (vd. `Predictor`), không lặp lại trong `api/`.
- Mỗi tính năng mới cần có test; PR không được làm giảm coverage.
- Không commit dữ liệu, model, `mlruns/`, `data/feedback/`, file `.env` (đã có trong `.gitignore`).
- Không ghi văn bản người dùng gốc ra log; feedback luôn đi qua `mask_pii`.
- Thay đổi ngưỡng chất lượng trong `tests/test_model_validation.py` phải được cả nhóm đồng ý.

## 6. Definition of Done

- [ ] Code + test, `make test` và `make lint` pass
- [ ] CI xanh
- [ ] Cập nhật tài liệu nếu thay đổi API, cấu hình hoặc kiến trúc
- [ ] Được review và merge qua PR
