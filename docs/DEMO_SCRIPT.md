# Kịch bản thuyết trình và demo (20 phút + 10 phút hỏi đáp)

Yêu cầu của đề: trình bày 15–20 phút, cộng 10 phút hỏi đáp; **mọi thành viên tham gia demo trực tiếp**; slide ở định dạng PowerPoint, Google Slides hoặc Canva.

| Thành viên | Vai trò (CONTRIBUTING.md) |
|---|---|
| Lê Dũng Ngọc | Data Engineer |
| Hớn Vĩ Dân | ML Engineer |
| Minh Trường | MLOps / Backend |
| Thắng Lợi | Monitoring & Responsible AI |

## 1. Chuẩn bị (30 phút trước giờ trình bày)

1. Đặt model RoBERTa đã train vào `models/roberta/` (model không nằm trong git, không train lại trên CPU được).
2. Dựng stack với RoBERTa, **không bật `scheduler`**: nếu đủ feedback, nó sẽ fine-tune RoBERTa trên CPU ngay giữa buổi demo.

   ```bash
   MODEL_NAME=roberta docker compose up -d mlflow trainer api prometheus alertmanager grafana
   curl localhost:8000/model/info       # model đang phục vụ = roberta
   ```

   Tắt sau buổi demo: `docker compose stop` (không dùng `-v`).
3. Mở MLflow có RoBERTa ở cổng 5002, chạy trong thư mục repo. Không dùng MLflow trong Docker (cổng 5001 trên máy demo), vì bản đó chưa có RoBERTa:

   ```bash
   .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002
   ```

   Đóng khung trợ lý bên phải trước khi chiếu.
4. Chạy `make simulate` (300 request bình thường, khoảng 30 giây) để Grafana có số liệu nền và model "nóng" lên. Bước này cũng giúp tỉ lệ `unknown` ổn định: khi ít request, vài câu ngoài miền là đủ bật cảnh báo.
5. Mở sẵn các tab theo thứ tự dùng:

| Tab | Địa chỉ | Dùng ở bước |
|---|---|---|
| Trang demo | http://localhost:8000/demo | 3 |
| Swagger | http://localhost:8000/docs | 3, 4 |
| MLflow | http://localhost:5002 | 2 |
| Grafana (folder *AG News MLOps*) | http://localhost:3000 | 6, 7 |
| Prometheus, tab Alerts | http://localhost:9090/alerts | 6, 7 |
| GitHub Actions | https://github.com/honvidan/MLOps/actions | 5 |

**Nếu tập dượt ngay trước buổi thật:** xong ít nhất 10 phút trước giờ demo, rồi `docker compose restart api` để xoá cửa sổ drift. Prometheus tính trên 5 phút gần nhất nên cảnh báo cũ không tắt ngay.

## 2. Phân bổ thời gian

Mỗi người trình bày **một khối liền nhau**: slide của mình rồi demo phần mình ngay sau đó, không chen ngang người khác. 25 slide chính và slide 26 dự phòng cho hỏi đáp, khoảng 13 phút 30 giây nói và 6 phút 30 giây demo.

| Thời gian | Người trình bày | Slide | Nội dung chính | Demo cuối khối | Phần đề |
|---|---|---|---|---|---|
| 0:00–4:30 | Lê Dũng Ngọc | 1–5 | Giới thiệu; bối cảnh 5.000 tin/ngày, use case, chỉ số 3 cấp; DataOps (loại 400 bài lỗi, pandera chặn pipeline) | Bước 1 | A, C |
| 4:30–9:30 | Hớn Vĩ Dân | 6–13 | Kiến trúc 4 luồng, công nghệ, trade-off; RoBERTa 0,949 so với DistilBERT 0,943 và baseline 0,919, luật champion; thí nghiệm, so sánh 8 model, ma trận nhầm lẫn, bản đồ câu | Bước 2 | B, C |
| 9:30–15:00 | Minh Trường | 14–18 | Đường đi của 1 request; semantic search và 95 cụm chủ đề; continuous training; 138 test, CI/CD | Bước 3, 4, 5 | C, D, F |
| 15:00–20:00 | Thắng Lợi | 19–25 | 11 cảnh báo, 4 nhóm metric; fairness, LIME, PII, đạo đức; hạn chế đã đo; kết quả; mời hỏi đáp | Bước 6, 7 | C, E |

**Nếu bị chậm giờ:** slide 3, 7 và 10 mỗi slide chỉ nói 20 giây; bỏ qua slide 23 (ảnh demo dự phòng); bỏ demo bước 5.

## 3. Demo trực tiếp (khoảng 6 phút 30 giây, chia vào cuối từng khối)

| # | Người làm | Thao tác | Điều cần chỉ ra | Thời gian |
|---|---|---|---|---|
| 1 | Lê Dũng Ngọc | `dvc dag`, mở `reports/data_quality.md` | 8 stage; các check pandera PASS; số bài bị loại | 0:45 |
| 2 | Hớn Vĩ Dân | MLflow (cổng 5002): Models → `agnews-classifier` | RoBERTa `@champion`, DistilBERT `@challenger`, baseline; metric của từng version. Độ trễ ghi ở đây đo trên GPU máy Mac, số CPU ở slide 9 | 1:00 |
| 3 | Minh Trường | `/demo`: dán câu a → "Find the topic"; dán câu e → "Show the words that mattered"; dán câu b hoặc bấm ví dụ "Not news" (câu mẫu ở dưới) | Câu a: Sports, chuyển Sports desk, thanh % của Sports gần đầy. Câu e: `Apple` tô đỏ vì hay gặp ở tin công nghệ, `shares`, `jumped` tô xanh; văn bản lạ ra "None of the four topics" (`unknown`, xem ở "Technical details") | 1:00 |
| 4 | Minh Trường | Mở `reports/last_retrain.json`, kết quả retrain đã chạy trước | DistilBERT học thêm 42 feedback, macro-F1 giảm từ 0,9428 xuống 0,9400 nên bị từ chối: quality gate hoạt động đúng | 0:45 |
| 5 | Minh Trường | GitHub Actions: lần chạy CI gần nhất | 3 job xanh: lint, pipeline + test, Docker smoke test | 0:30 |
| 6 | Thắng Lợi | `make simulate-ood`, mở Grafana và Prometheus Alerts | Tỉ lệ `unknown` tăng; `HighOutOfDomainRate` bật sau hơn 1 phút | 1:15 |
| 7 | Thắng Lợi | `make simulate-drift`, rồi `curl localhost:8000/drift` | `drift_detected: true`, PSI độ dài, nhãn, độ tự tin vượt 0,25; alert `PredictedLabelShift` bật sau hơn 1 phút | 1:15 |

**Câu mẫu cho bước 3** (đã thử với RoBERTa trên Docker ngày 23/12):

| Câu | Kết quả |
|---|---|
| a. `Real Madrid beat Barcelona 3-1 in the Spanish league on Saturday.` | `Sports`, 99,4%, `sports-desk` |
| b. `SELECT * FROM users WHERE id = 1;` | `unknown`, `human-review` |
| c. `Preheat the oven to 180 degrees, whisk two eggs with sugar and fold in the flour gently.` | `unknown`, `human-review` |
| d. `Oil prices climbed to a record high as investors worried about supply.` | `Business`, 95,7%, `business-desk` |
| e. `Apple shares jumped 6% after the company reported record iPhone sales in the holiday quarter.` | `Business`, 70,5%, `business-desk` |

Mục "Search" trên `/demo` chỉ chạy khi có chỉ mục ở `models/search_index/`; chưa có thì báo lỗi, đừng bấm. Lần tìm đầu tiên mất vài giây để nạp model, nên tìm thử một câu trước khi trình bày. Mục "Topics" cần thêm cụm từ `make topics`.

**Lưu ý cho bước 4:** không chạy `make simulate-feedback` hay `docclass.scheduler --once` trong buổi demo, vì sẽ fine-tune RoBERTa trên CPU.

**Lưu ý cho bước 6 và 7:** Thắng Lợi chạy `make simulate-ood` (khoảng 20 giây) ngay khi bắt đầu khối, rồi `make simulate-drift` (khoảng 1 phút) trước khi demo hơn 1 phút, vì cảnh báo cần thời gian mới bật. `DriftDetected` thường bật ngay từ bước 6, do câu ngoài miền cũng làm lệch độ dài và độ tự tin. `SlowModelInference` có thể bật theo ở bước 7 vì văn bản dài; đây là cảnh báo thật, không phải lỗi demo.

## 4. Phương án dự phòng

| Sự cố | Xử lý |
|---|---|
| Stack không lên hoặc mạng lỗi | Dùng slide 23 (ảnh chụp `/demo`, Grafana, MLflow), slide 9 và 11 (số liệu đã chạy thật) |
| Bị hỏi về lần retrain được promote | Nói kết quả lần chạy thử với baseline ở slide 16 (challenger 0,8967 so với 0,8958, promote lên version 3) |
| Alert chưa bật | Mở panel drift/OOD trên Grafana để chỉ chỉ số đang tăng; Prometheus đánh giá luật theo chu kỳ nên alert bật chậm vài chục giây |
| RoBERTa chậm trên máy demo | Chạy API với `MODEL_NAME=distilbert` hoặc `MODEL_NAME=baseline`; luật champion có ngưỡng độ trễ chính vì trường hợp này |

**Sau buổi tập:** kiểm tra lại `GET /model/info` trước buổi thật, model đang phục vụ phải là `roberta`.

## 5. Câu hỏi hỏi đáp thường gặp

Mọi thành viên phải trả lời được câu hỏi về mọi phần; cột cuối là người trả lời chính.

| Câu hỏi | Ý chính để trả lời | Người trả lời chính |
|---|---|---|
| Vì sao cần ML, không dùng luật từ khoá? | Một hãng tin đưa mọi chủ đề; từ khoá trùng giữa chủ đề ("Apple" ở Business và Sci/Tech); có sẵn 120.000 bài gán nhãn | Lê Dũng Ngọc |
| Làm sao biết không có rò rỉ train/test? | Loại 32 bài train trùng test (khớp chính xác sau khi chuẩn hoá); pandera kiểm tra leakage = 0. Có 13% bài test **gần** giống bài train (cùng tin, hãng khác đăng); bỏ chúng thì F1 không giảm (0,951) và RoBERTa vẫn hơn | Lê Dũng Ngọc |
| Sao chỗ ghi ngưỡng 250 ms, chỗ ghi 300 ms? | Hai ngưỡng khác nhau: 250 ms cho cả request `/predict` (cảnh báo `HighLatencyP95`), 300 ms cho riêng model khi chọn champion. RoBERTa: cả request 100–148 ms, riêng model 39 ms trên M3 Pro, 290 ms trên CPU Colab | Hớn Vĩ Dân |
| Sao F1 của DistilBERT lúc 0,943, lúc 0,944? | Hai lần train: 0,943 là bản trong hệ thống (slide 9), 0,944 là lần train lại để so 8 model (slide 11 và 26) | Hớn Vĩ Dân |
| Vì sao chọn RoBERTa khi chậm hơn DistilBERT? | Bài toán ưu tiên độ chính xác; F1 0,949 so với 0,943, McNemar p = 0,005 nên không phải do may rủi. p95 39 ms trên máy demo; trên CPU Colab là 290 ms, vượt mục tiêu 250 ms, nên máy yếu thì cần GPU hoặc dùng DistilBERT | Hớn Vĩ Dân |
| Phần máy tự quyết, DistilBERT đúng hơn (96,2% so với 95,9%), sao vẫn chọn RoBERTa? | Coverage gần như nhau (95,4% và 95,0%), khác ở cách chấm: DistilBERT loại tin có độ tự tin thấp, RoBERTa loại tin xa mọi chủ đề. Cùng chấm bằng độ tự tin ở coverage 95% thì RoBERTa 96,6%, DistilBERT 96,3%. Nhóm đổi 0,3 điểm này lấy khả năng bắt văn bản lạ (50/58 so với 31/58) | Hớn Vĩ Dân |
| So OOD như vậy có công bằng không? | Mở slide 26. Bảng chính (slide 9) thì chưa, vì cách chấm khác nhau. Cùng Mahalanobis: RoBERTa bắt 88%, DistilBERT 76%. Cùng độ tự tin: RoBERTa 48%, DistilBERT 53%. Lợi thế chủ yếu đến từ Mahalanobis | Hớn Vĩ Dân |
| Gõ thêm "Tech Tech" vào câu Apple thì nhãn đổi, sao vậy? | Câu này vốn gần ranh giới Business và Sci/Tech (slide 13), thêm từ là bị kéo sang. Đo trên 1.834 tin: 2,3% số lần chèn từ khoá làm lật sang nhãn sai. Hướng cải thiện: chuyển người duyệt khi hai nhãn sát điểm, bắt được khoảng một nửa số tin bị lật | Hớn Vĩ Dân |
| RoBERTa còn để lọt văn bản ngoài miền nào? | Khoảng cách Mahalanobis bắt 50/58 câu, thêm luật từ lạ của API là 51/58; yếu nhất là mã nguồn và log, chỉ bắt 2/6, nên câu SQL trong demo ra `unknown` không có nghĩa là mã nào cũng bắt được | Hớn Vĩ Dân |
| OOD làm thế nào khi không có dữ liệu OOD lúc train? | RoBERTa đo khoảng cách Mahalanobis tới 4 chủ đề, ngưỡng chọn trên tập val để giữ 95% tin trong miền; cộng luật văn bản rỗng. DistilBERT và baseline dùng độ tự tin | Hớn Vĩ Dân |
| Retrain có làm model tệ đi không? | Promote có điều kiện trên tập test cố định, không lớp nào tụt quá 2% F1; bản cũ lưu ở `models/archive/` và MLflow | Minh Trường |
| Feedback bị đầu độc thì sao? | Feedback mặc định **chờ người duyệt**, duyệt ở trang `/review`. Bản demo chưa có đăng nhập, khi vận hành thật cần thêm. Sau đó còn gate trước khi promote, gộp spam, đồng thuận ≥ 0,67 khi cùng một bài có nhiều nhãn, cách ly mẫu trùng test | Minh Trường |
| Có drift nhưng không có nhãn thì sao? | Chỉ cảnh báo, không retrain, vì retrain không có nhãn mới không sửa được model. Đo bằng PSI và Jensen-Shannon, nên không thấy được concept drift thuần tuý; việc đó dựa vào tỉ lệ người dùng sửa nhãn | Thắng Lợi |
| Scale thế nào? | API gần như không trạng thái; nhiều replica cần PostgreSQL cho feedback và Redis cho cache, drift | Minh Trường |
| CI/CD kiểm tra gì? | Lint; DVC pipeline với DistilBERT tí hon + 138 test; build image, train baseline trong container, smoke test; đẩy image lên GHCR | Minh Trường |
| Công bằng gì với bài toán tin tức? | Chất lượng không đều giữa lớp và nguồn tin; baseline học lối tắt "AFP", RoBERTa gần như không lệch AFP; đổi giới tính trong câu làm 0,2% tin đổi nhãn (baseline 3,0%) | Thắng Lợi |
| Bảo vệ dữ liệu cá nhân thế nào? | Che email, số điện thoại, URL, số thẻ từ bước prepare; không log nội dung; còn thiếu NER cho tên riêng | Thắng Lợi |
