# Kịch bản thuyết trình và demo (20 phút + 10 phút hỏi đáp)

Yêu cầu của đề: trình bày 15–20 phút, cộng 10 phút hỏi đáp; **mọi thành viên tham gia demo trực tiếp**; slide ở định dạng PowerPoint, Google Slides hoặc Canva.

| Thành viên | Vai trò (CONTRIBUTING.md) |
|---|---|
| Lê Dũng Ngọc | Data Engineer |
| Hớn Vĩ Dân | ML Engineer |
| Minh Trường | MLOps / Backend |
| Thắng Lợi | Monitoring & Responsible AI |

## 1. Chuẩn bị (30 phút trước giờ trình bày)

1. Tải `agnews_results.zip` (kết quả Colab ngày 20/12: `models/`, `reports/`, `mlflow.db`, `mlruns/`) và giải nén vào thư mục repo. Nhờ đó champion là DistilBERT đã train sẵn, không phải train lại trên CPU.
2. Dựng stack. Service `trainer` thấy `models/champion.json` đã có nên bỏ qua bước train:

   ```bash
   docker compose up -d --build
   docker compose ps                    # các service có healthcheck đều "healthy"
   curl localhost:8000/model/info       # champion = distilbert
   ```

3. Tạo số liệu nền cho Grafana:

   ```bash
   export PYTHONPATH=src:.              # Windows PowerShell: $env:PYTHONPATH="src;."
   make simulate                        # 300 request bình thường
   ```

4. Gửi thử 1 tin trên `/demo` để model "nóng" lên (lần gọi đầu sau khởi động chậm hơn hẳn các lần sau).
5. Mở sẵn các tab theo thứ tự dùng:

| Tab | Địa chỉ | Dùng ở bước |
|---|---|---|
| Trang demo | http://localhost:8000/demo | 3 |
| Swagger | http://localhost:8000/docs | 3, 6 |
| MLflow | http://localhost:5000 | 2, 6 |
| Grafana (folder *AG News MLOps*) | http://localhost:3000 | 4, 5 |
| Prometheus, tab Alerts | http://localhost:9090/alerts | 4, 5 |
| GitHub Actions | https://github.com/honvidan/MLOps/actions | 7 |

## 2. Phân bổ thời gian

| Thời gian | Slide | Người trình bày | Nội dung chính | Phần đề |
|---|---|---|---|---|
| 0:00–0:30 | 1 | Lê Dũng Ngọc | Giới thiệu nhóm và đề tài | – |
| 0:30–3:00 | 2–4 | Lê Dũng Ngọc | Bối cảnh 5.000 tin/ngày, 5 nhóm người dùng, chỉ số 3 cấp | A |
| 3:00–5:30 | 5–7 | Hớn Vĩ Dân | Kiến trúc 4 luồng, lựa chọn công nghệ, trade-off | B |
| 5:30–6:15 | 8 | Lê Dũng Ngọc | DataOps: loại 400 bài lỗi, pandera chặn pipeline | C |
| 6:15–7:15 | 9 | Hớn Vĩ Dân | DistilBERT 0,943 so với baseline 0,919, luật chọn champion | C |
| 7:15–9:00 | 10–11 | Minh Trường | Đường đi của 1 request, vòng continuous training | C |
| 9:00–9:45 | 12 | Thắng Lợi | 11 cảnh báo, 4 nhóm metric | C |
| 9:45–11:00 | 13–14 | Thắng Lợi | 83 test, CI/CD 3 job | D |
| 11:00–12:00 | 15 | Thắng Lợi | Fairness, LIME, PII, đạo đức | E |
| 12:00–12:30 | 16 | Lê Dũng Ngọc | Bản đồ tài liệu | F |
| 12:30–19:00 | 17 | **Cả nhóm** | **Demo trực tiếp**, xem mục 3 | C, D |
| 19:00–19:40 | 18 | Hớn Vĩ Dân | Hạn chế đã đo | – |
| 19:40–20:00 | 19–20 | Hớn Vĩ Dân | Kết quả, bước tiếp, chuyển sang hỏi đáp | – |

**Nếu bị chậm giờ:** slide 3 và 6 mỗi slide chỉ nói 20 giây; slide 16 bỏ qua; ở demo bỏ bước 7.

## 3. Demo trực tiếp (slide 17, khoảng 6 phút 30 giây)

| # | Người làm | Thao tác | Điều cần chỉ ra | Thời gian |
|---|---|---|---|---|
| 1 | Lê Dũng Ngọc | `dvc dag`, mở `reports/data_quality.md` | 7 stage; các check pandera PASS; số bài bị loại | 0:45 |
| 2 | Hớn Vĩ Dân | MLflow: so sánh 2 run baseline và DistilBERT; Models → `agnews-classifier` | Params, metrics, alias `@champion` và `@challenger` | 1:00 |
| 3 | Minh Trường | `/demo`: dán tin bóng đá → Predict → Explain; dán công thức nấu ăn | `Sports`, `sports-desk`; từ tô xanh/đỏ; văn bản lạ ra `unknown`, `human-review` | 1:00 |
| 4 | Thắng Lợi | `make simulate-ood`, mở Grafana và Prometheus Alerts | Tỉ lệ `unknown` tăng; `HighOutOfDomainRate` bật sau khoảng 1 phút | 1:00 |
| 5 | Thắng Lợi | `make simulate-drift`, rồi `curl localhost:8000/drift` | `drift_detected: true`, các chỉ số PSI vượt 0,25; alert `DriftDetected` | 0:45 |
| 6 | Minh Trường | `make simulate-feedback`, rồi `python -m docclass.scheduler --api-url http://localhost:8000 --once` | Log quyết định retrain; `/model/info` có version mới nếu được promote, hoặc `rejected` kèm lý do | 1:15 |
| 7 | Thắng Lợi | GitHub Actions: lần chạy CI gần nhất | 3 job xanh: lint, pipeline + test, Docker smoke test | 0:30 |

**Điều cần nói rõ ở bước 6:** retrain với DistilBERT trên CPU mất vài phút. Nếu đang chờ, Hớn Vĩ Dân trình bày lại slide 9 trong lúc đó. Kết quả có thể là `rejected` nếu challenger không tốt hơn trên tập test cố định; đây là quality gate hoạt động đúng, không phải lỗi.

## 4. Phương án dự phòng

| Sự cố | Xử lý |
|---|---|
| Stack không lên hoặc mạng lỗi | Chạy local: `make serve` và `make mlflow-ui` (dùng `mlflow.db` đã giải nén); hoặc chỉ dùng slide 9 và 11 (số liệu đã chạy thật) |
| Retrain chưa xong khi hết giờ | Nói kết quả lần chạy thử ở slide 11 (challenger 0,8967 so với 0,8958, promote lên version 3) |
| Alert chưa bật | Mở panel drift/OOD trên Grafana để chỉ chỉ số đang tăng; Prometheus đánh giá luật theo chu kỳ nên alert bật chậm vài chục giây |
| DistilBERT chậm trên máy demo | Chạy API với `MODEL_NAME=baseline` để ép dùng baseline; luật champion có ngưỡng độ trễ chính vì trường hợp này |
| `/admin/*` báo 401 | Thêm header `X-Admin-Token: $ADMIN_TOKEN` |

**Sau buổi tập:** nếu đã promote, kiểm tra lại `GET /model/info` trước buổi thật để demo bắt đầu từ cùng trạng thái (giải nén lại `agnews_results.zip` nếu cần).

## 5. Câu hỏi hỏi đáp thường gặp

Mọi thành viên phải trả lời được câu hỏi về mọi phần; cột cuối là người trả lời chính.

| Câu hỏi | Ý chính để trả lời | Người trả lời chính |
|---|---|---|
| Vì sao cần ML, không dùng luật từ khoá? | Một hãng tin đưa mọi chủ đề; từ khoá trùng giữa chủ đề ("Apple" ở Business và Sci/Tech); có sẵn 120.000 bài gán nhãn | Lê Dũng Ngọc |
| Làm sao biết không có rò rỉ train/test? | Loại 32 bài train trùng test; pandera kiểm tra leakage = 0; tập test 7.600 bài giữ nguyên | Lê Dũng Ngọc |
| Vì sao DistilBERT mà không phải BERT/RoBERTa? | Nhỏ hơn BERT 40%, nhanh hơn 60%; đã thử RoBERTa nhưng mới đo 300 mẫu; luật champion quyết định bằng số đo | Hớn Vĩ Dân |
| DistilBERT chính xác hơn nhưng OOD kém hơn, xử lý sao? | Nêu rõ là hạn chế; hướng: energy score, Mahalanobis trên embedding; baseline vẫn là challenger | Hớn Vĩ Dân |
| OOD làm thế nào khi không có dữ liệu OOD lúc train? | Ngưỡng độ tự tin chọn trên tập val để giữ 95% tin trong miền, cộng luật tỉ lệ từ lạ và văn bản rỗng | Hớn Vĩ Dân |
| Retrain có làm model tệ đi không? | Promote có điều kiện trên tập test cố định, không lớp nào tụt quá 2% F1; bản cũ lưu ở `models/archive/` và MLflow | Minh Trường |
| Feedback bị đầu độc thì sao? | 4 lớp: cổng `verified`, đồng thuận ≥ 0,67 và gộp spam, cách ly mẫu trùng test, gate trước khi promote | Minh Trường |
| Có drift nhưng không có nhãn thì sao? | Chỉ cảnh báo, không retrain, vì retrain không có nhãn mới không sửa được model | Minh Trường |
| Scale thế nào? | API gần như không trạng thái; nhiều replica cần PostgreSQL cho feedback và Redis cho cache, drift | Minh Trường |
| CI/CD kiểm tra gì? | Lint; DVC pipeline với DistilBERT tí hon + 83 test; build image, train baseline trong container, smoke test; đẩy image lên GHCR | Thắng Lợi |
| Công bằng gì với bài toán tin tức? | Chất lượng không đều giữa lớp và nguồn tin; baseline học lối tắt "AFP", DistilBERT giảm lệch AFP còn 0,3 điểm; counterfactual giới tính 0,6% | Thắng Lợi |
| Bảo vệ dữ liệu cá nhân thế nào? | Che email, số điện thoại, URL, số thẻ từ bước prepare; không log nội dung; còn thiếu NER cho tên riêng | Thắng Lợi |
