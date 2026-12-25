# Phần A: Định nghĩa bài toán và yêu cầu

> Bối cảnh doanh nghiệp dưới đây là **giả định** để đặt bài toán vào tình huống thực tế. Các con số về lưu lượng, chi phí nhân sự là ước lượng; các con số về model là của champion RoBERTa, lấy từ `reports/model_comparison.md` (tập test chuẩn AG News, 7.600 bài).

## 1. Phát biểu bài toán

### 1.1 Bối cảnh

Một công ty theo dõi truyền thông (media monitoring) nhận tin tiếng Anh từ các hãng thông tấn (Reuters, AP, AFP, Yahoo/wire khác), khoảng **5.000 tin mỗi ngày**. Mỗi tin cần được chuyển cho đúng bàn biên tập:

| Chủ đề | Bàn nhận tin (`route_to`) |
|---|---|
| World | `international-desk` |
| Sports | `sports-desk` |
| Business | `business-desk` |
| Sci/Tech | `tech-desk` |
| Ngoài phạm vi (không phải tin tức, quá ngắn, không chắc chắn) | `human-review` |

Hiện tại 2 biên tập viên trực ca đọc tiêu đề và mô tả rồi phân loại bằng tay, mất khoảng 20–30 giây mỗi tin. Vào giờ cao điểm (sự kiện thể thao lớn, công bố kết quả kinh doanh quý), hàng đợi dồn lên, tin đến bàn biên tập chậm 30–60 phút và khoảng 8–10% tin bị chuyển nhầm bàn.

### 1.2 Phát biểu

Xây dựng hệ thống **tự động phân loại tin tức tiếng Anh vào 4 chủ đề và định tuyến tới bàn biên tập** trong thời gian dưới một giây. Hệ thống phải:

1. Tự nhận biết khi không chắc chắn hoặc khi văn bản nằm ngoài phạm vi, và chuyển những tin đó cho người duyệt thay vì đoán.
2. Học lại từ nhãn mà biên tập viên sửa.
3. Tự phát hiện khi dòng tin thay đổi (drift) để retrain, và chỉ thay model khi model mới không kém hơn (F1 trên test giảm tối đa 0,002).
4. Có thể giải thích vì sao một tin được xếp vào chủ đề đó.

### 1.3 Vì sao dùng ML

- Luật theo từ khoá hoặc theo tên hãng tin không đủ: một hãng tin đưa tin mọi chủ đề, và nhiều từ khoá xuất hiện ở nhiều chủ đề ("Apple" trong Business và Sci/Tech).
- Có sẵn dữ liệu gán nhãn công khai (AG News, 120.000 bài train) đúng định dạng tiêu đề và mô tả ngắn.
- Sai sót có chi phí thấp và sửa được (một tin bị chuyển nhầm bàn chỉ tốn vài phút để chuyển lại), nên tự động hoá có kiểm soát bằng ngưỡng là chấp nhận được.

## 2. Người dùng và use case

### 2.1 Các bên liên quan

| Vai trò | Nhu cầu chính |
|---|---|
| Biên tập viên bàn chủ đề | Nhận đúng tin của bàn mình, nhanh; báo lại khi bị chuyển nhầm |
| Người duyệt (`human-review`) | Hàng đợi chỉ gồm tin thật sự khó; thấy được lý do model không chắc chắn |
| Trưởng ban biên tập | Theo dõi tỉ lệ tự động, tỉ lệ chuyển nhầm, thời gian tin đến bàn |
| Kỹ sư MLOps | Theo dõi sức khoẻ model và dịch vụ, nhận cảnh báo, retrain và rollback an toàn |
| Hệ thống tích hợp (CMS, pipeline nhận tin) | API ổn định, có tài liệu, xử lý được theo lô |

### 2.2 Use case

| ID | Use case | Tác nhân | Luồng chính | Endpoint / thành phần |
|---|---|---|---|---|
| UC1 | Phân loại và định tuyến một tin | Hệ thống nhận tin | Gửi tiêu đề và mô tả, nhận nhãn, độ tự tin, xác suất cả 4 chủ đề, `route_to` | `POST /predict` |
| UC2 | Phân loại theo lô | Hệ thống nhận tin | Gửi tối đa 256 tin mỗi lần | `POST /predict/batch` |
| UC3 | Chuyển tin ngoài phạm vi cho người duyệt | Hệ thống, người duyệt | Văn bản rỗng, nhiều từ lạ hoặc quá xa 4 chủ đề thì trả `unknown` và `route_to = human-review` | `OODDetector` |
| UC4 | Giải thích quyết định | Biên tập viên, người duyệt | Xem các từ ủng hộ hoặc phản đối nhãn | `POST /explain`, trang `/demo` |
| UC5 | Sửa nhãn sai | Biên tập viên | Gửi nhãn đúng kèm `request_id`; văn bản được che PII trước khi lưu | `POST /feedback` |
| UC6 | Duyệt feedback trước khi dùng để train | Kỹ sư MLOps | Đánh dấu feedback đã xác thực để chống đầu độc dữ liệu | `/review`, `POST /admin/feedback/verify` |
| UC7 | Theo dõi và nhận cảnh báo | Kỹ sư MLOps, trưởng ban | Dashboard độ trễ, lỗi, drift, OOD, tỉ lệ sửa nhãn; cảnh báo qua Alertmanager | Prometheus, Grafana, Alertmanager |
| UC8 | Retrain và promote tự động | Scheduler | Có drift hoặc đủ feedback thì train challenger, so với champion trên tập test cố định, chỉ promote khi không kém hơn, rồi nạp lại API | `docclass.scheduler`, `docclass.retrain`, `POST /admin/reload` |
| UC9 | Rollback model | Kỹ sư MLOps | Trỏ alias `@champion` về version cũ trong MLflow Registry rồi nạp lại | MLflow Registry, `POST /admin/reload` (xem `docs/USER_GUIDE.md`) |

### 2.3 User story tiêu biểu

- *Là biên tập viên bàn Sports*, tôi muốn tin bóng đá đến bàn tôi trong vài giây sau khi hãng tin phát, để đăng bài trước đối thủ.
- *Là người duyệt*, tôi muốn hàng đợi của mình chỉ có những tin model thật sự không chắc chắn, để không phải đọc lại những tin hiển nhiên.
- *Là biên tập viên*, khi bị chuyển nhầm một tin, tôi muốn bấm sửa nhãn một lần và biết rằng hệ thống sẽ học từ đó.
- *Là kỹ sư MLOps*, tôi muốn được cảnh báo khi phân phối tin thay đổi (ví dụ mùa World Cup), và muốn model mới chỉ được thay khi nó không làm tụt chất lượng.

## 3. Yêu cầu

### 3.1 Yêu cầu chức năng

| ID | Yêu cầu | Use case |
|---|---|---|
| FR-01 | Phân loại một văn bản tiếng Anh vào World, Sports, Business, Sci/Tech, trả về nhãn, độ tự tin, xác suất cả 4 chủ đề và bàn nhận tin | UC1 |
| FR-02 | Hỗ trợ phân loại theo lô tối đa 256 văn bản | UC2 |
| FR-03 | Trả `unknown` và chuyển `human-review` khi văn bản rỗng, có tỉ lệ từ ngoài từ điển > 75% hoặc điểm trong miền dưới ngưỡng (RoBERTa: khoảng cách Mahalanobis; DistilBERT, baseline: độ tự tin) | UC3 |
| FR-04 | Giải thích dự đoán bằng LIME hoặc trọng số tuyến tính | UC4 |
| FR-05 | Nhận feedback sửa nhãn, che PII trước khi lưu | UC5 |
| FR-06 | Chỉ dùng feedback đã xác thực và đạt đồng thuận để train lại | UC6, UC8 |
| FR-07 | Phát hiện drift về độ dài, từ vựng, phân phối nhãn và độ tự tin | UC7, UC8 |
| FR-08 | Retrain tự động khi có drift kèm đủ nhãn mới, hoặc khi đủ feedback; promote có điều kiện; nạp lại model không cần khởi động lại API | UC8 |
| FR-09 | Lưu version model, tham số, metric trong MLflow; quản lý champion và challenger bằng alias | UC8, UC9 |
| FR-10 | Xuất metric Prometheus và cảnh báo theo luật | UC7 |

### 3.2 Yêu cầu phi chức năng

| ID | Yêu cầu | Cách kiểm tra |
|---|---|---|
| NFR-01 | p95 độ trễ cả request `/predict` < 250 ms trên CPU. Riêng model: p95 ≤ 300 ms mới được làm champion | Alert `HighLatencyP95` (cả request); luật chọn champion và `tests/test_model_validation.py` (riêng model) |
| NFR-02 | Tỉ lệ lỗi 5xx < 5% | Alert `HighErrorRate` |
| NFR-03 | Chạy được trên 1 máy 4 vCPU, 4–8 GB RAM, không cần GPU khi phục vụ | `docker compose up` |
| NFR-04 | Tái lập được: cùng dữ liệu và tham số cho cùng kết quả | DVC (`dvc.yaml`, `params.yaml`), `seed: 42` |
| NFR-05 | Không lưu PII dạng rõ (email, số điện thoại, URL, số thẻ) | `mask_pii`, test trong `tests/test_text.py` |
| NFR-06 | Model mới không được deploy nếu tụt macro-F1 hoặc có lớp tụt F1 quá 2% | Luật promote trong `src/docclass/retrain.py` |
| NFR-07 | Mọi thay đổi code đi qua lint, test và build Docker tự động | `.github/workflows/ci.yml` |

## 4. Chỉ số thành công

### 4.1 Cấp kinh doanh

| Chỉ số | Mục tiêu | Hiện tại (RoBERTa) | Cách đo |
|---|---|---|---|
| Tỉ lệ tin tự động định tuyến (không phải `human-review`) | ≥ 90% | **95,0%** (`test_coverage`) | `docclass_ood_total` / tổng dự đoán |
| Độ chính xác trên phần tự động định tuyến | ≥ 93% | **95,9%** (`test_selective_accuracy`) | Đánh giá trên tập test, feedback thực tế |
| Tỉ lệ tin bị biên tập viên sửa nhãn | ≤ 10% mỗi giờ | Theo dõi khi vận hành | Alert `HighCorrectionRate` |
| Thời gian tin đến bàn biên tập | < 5 giây (so với 30–60 phút giờ cao điểm) | < 1 giây | Độ trễ API |
| Giờ công phân loại tiết kiệm | ≥ 30 giờ/ngày | Khoảng 33 giờ/ngày *(ước lượng)* | 5.000 tin × 95% tự động × 25 giây |

### 4.2 Cấp hệ thống

| Chỉ số | Mục tiêu | Hiện tại | Cách đo |
|---|---|---|---|
| p95 độ trễ `/predict` | < 250 ms | 100–148 ms cả request trong Docker, riêng model 39,0 ms (M3 Pro). **Chưa đạt trên CPU Colab:** riêng model 290 ms | `docclass_api_request_latency_seconds`, `docclass_model_inference_seconds` |
| Tỉ lệ lỗi 5xx | < 5% | Theo dõi khi vận hành | `docclass_api_requests_total{status}` |
| Thông lượng | ≥ 100 tin/giây trên 1 CPU | **Chưa đạt:** khoảng 36 tin/giây (RoBERTa, theo lô); baseline 19.000. Lưu lượng 5.000 tin/ngày trung bình chỉ cần khoảng 0,06 tin/giây | `throughput_docs_per_s` |
| Thời gian phát hiện drift | ≤ 1 chu kỳ scheduler (10 phút) | 10 phút | `retrain.check_interval_s` |

### 4.3 Cấp model

| Chỉ số | Mục tiêu | Hiện tại (RoBERTa) |
|---|---|---|
| Macro-F1 trên test | ≥ 0,90 | **0,949** |
| F1 lớp thấp nhất | ≥ 0,85 | **0,922** (Business) |
| Calibration (ECE) | ≤ 0,05 | **0,007** |
| Phát hiện văn bản ngoài miền (AUROC) | ≥ 0,80 | **0,975** |

## 5. Phạm vi và ràng buộc

### 5.1 Trong phạm vi

- Văn bản tiếng Anh ngắn (tiêu đề + mô tả, tối đa 1.000 ký tự khi train), đơn nhãn, 4 chủ đề cố định.
- Pipeline dữ liệu, train, đánh giá, chọn champion, phục vụ qua REST API, giám sát, retrain từ feedback.
- Ba model: RoBERTa fine-tune (champion), DistilBERT fine-tune (challenger) và TF-IDF + Logistic Regression (mốc so sánh), chọn bằng số đo.

### 5.2 Ngoài phạm vi

- Ngôn ngữ khác tiếng Anh, văn bản dài (toàn văn bài báo), phân loại đa nhãn hoặc phân cấp chủ đề con.
- Thu thập tin trực tiếp từ hãng tin (giả định đã có hệ thống gửi tin vào API).
- Giao diện biên tập hoàn chỉnh (chỉ có trang `/demo` và Swagger).
- Xác thực người dùng: API không có đăng nhập, kể cả endpoint quản trị `/admin/*`.

### 5.3 Ràng buộc

| Loại | Ràng buộc | Ảnh hưởng tới thiết kế |
|---|---|---|
| Phần cứng | Phục vụ bằng CPU; GPU chỉ có tạm thời trên Colab | Luật chọn champion có ngưỡng độ trễ; baseline luôn sẵn sàng làm dự phòng |
| Dữ liệu | AG News chỉ dùng cho học tập và nghiên cứu; dữ liệu năm 2004–2005 | Không thương mại hoá; drift theo thời gian là có thật và cần giám sát |
| Nhãn | Feedback từ người có thể sai hoặc bị cố ý đầu độc | Cổng xác thực, bỏ phiếu đa số, tập test cố định |
| Thời gian | 4 tuần, nhóm 3–4 người | Dùng công cụ phổ biến (MLflow, DVC, Prometheus) thay vì tự viết |
| Chi phí | Không có ngân sách cloud | Mọi thứ chạy bằng Docker Compose trên 1 máy, CI trên GitHub Actions miễn phí |

## 6. Giả định và rủi ro

| Rủi ro | Khả năng | Ảnh hưởng | Giảm thiểu |
|---|---|---|---|
| Dòng tin thay đổi theo mùa hoặc sự kiện (World Cup, bầu cử) | Cao | Tụt độ chính xác, lệch phân phối nhãn | Giám sát drift, retrain khi có nhãn mới |
| Business và Sci/Tech dễ nhầm với nhau | Cao | Chuyển nhầm giữa 2 bàn | Theo dõi F1 từng lớp, ngưỡng OOD đưa tin mơ hồ sang người duyệt |
| Feedback sai hoặc bị đầu độc | Trung bình | Model học sai | Chỉ dùng feedback đã xác thực, đồng thuận ≥ 0,67, kiểm tra trên tập test cố định |
| RoBERTa quá chậm trên CPU của máy đích | Trung bình | Vi phạm NFR-01 | Ngưỡng độ trễ trong luật chọn champion; DistilBERT và baseline làm dự phòng |
| Thiên lệch theo nguồn tin hoặc khu vực | Trung bình | Đối xử không đều giữa các tin | Báo cáo fairness và counterfactual (xem `docs/RESPONSIBLE_AI.md`) |
