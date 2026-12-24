# AI có trách nhiệm

> Số liệu dưới đây đo trên model TF-IDF ở phiên bản trước của repo. Sau khi chạy `dvc repro`, bảng cập nhật nằm ở `reports/fairness.md` (stage `fairness` chạy trên champion hiện tại); thay số trong tài liệu này bằng số của champion khi nộp báo cáo.

Số liệu dưới đây lấy từ `reports/fairness.md` của model `tfidf_linearsvm` (train trên toàn bộ 108.000 bài, đánh giá trên 7.600 bài test). Chạy lại bằng `make fairness` sau mỗi lần train.

## 1. Fairness và bias

Văn bản không có thuộc tính nhân khẩu học như hồ sơ khách hàng, nên nhóm phân tích bias theo 3 hướng phù hợp với bài toán định tuyến.

### 1.1 Theo chủ đề

| Lớp | Precision | Recall | F1 | Tỉ lệ bị đẩy sang `unknown` |
|---|---|---|---|---|
| Business | 0,894 | 0,892 | 0,893 | 6,7% |
| Sci/Tech | 0,896 | 0,906 | 0,901 | 7,4% |
| Sports | 0,960 | 0,983 | 0,972 | 2,3% |
| World | 0,940 | 0,910 | 0,925 | 4,3% |

- Chênh lệch recall lớn nhất giữa các lớp là **9,2 điểm %** (Sports so với Business).
- Business và Sci/Tech hay bị nhầm với nhau nhất: 143 bài Business bị đoán là Sci/Tech và 117 bài ngược lại (tin về công ty công nghệ, cổ phiếu Google, Apple...). Hệ quả vận hành: bộ phận Business và Tech nhận nhiều văn bản sai hơn, và văn bản của hai lớp này bị chuyển sang human-review nhiều gấp khoảng 3 lần Sports. Gánh nặng xử lý thủ công không chia đều giữa các bộ phận.
- Giảm thiểu: theo dõi F1 từng lớp trên MLflow (`test_f1_*`), cho phép route văn bản giáp ranh tới cả hai bộ phận, ưu tiên thu feedback ở hai lớp này.

### 1.2 Theo nguồn tin

Nguồn tin được suy ra từ phần đầu bài (Reuters, AP, AFP...) bằng `detect_source()`. Nguồn **không** là feature của model, chỉ dùng để kiểm tra.

| Nguồn | n | Accuracy | Lệch so với tổng |
|---|---|---|---|
| Reuters | 784 | 0,936 | +1,4 điểm % |
| AP | 537 | 0,931 | +0,8 |
| Không ghi nguồn | 6.001 | 0,922 | -0,1 |
| AFP | 199 | 0,884 | **-3,8** |
| Yahoo/khác | 79 | 0,924 | +0,1 |

- Không nguồn nào lệch quá ngưỡng cảnh báo 5 điểm %, nhưng AFP thấp nhất.
- AFP có tỉ lệ chủ đề rất lệch (72% bài World trong train), và model đã học "AFP" như một shortcut. Kiểm chứng bằng `/explain` với câu "AFP - Shares in Asian markets rose on Monday as investors bought exporters.": model vẫn đoán Business, nhưng từ `afp` có trọng số LIME **-0,36** cho Business, lớn hơn mọi từ nội dung (`markets` +0,17, `shares` +0,15). Bài AFP về kinh tế vì thế dễ bị kéo về World.
- Giảm thiểu: xoá tên hãng tin và dòng đề mục (`Reuters - `, `(AP)`) trong `clean_text` trước khi train, rồi so sánh lại bảng này.
- Với email nội bộ, "nguồn" tương ứng với phòng ban hay khách hàng gửi đến. Cần cùng kiểu kiểm tra để một nhóm khách không bị định tuyến sai nhiều hơn.

### 1.3 Counterfactual

Thay từ nhạy cảm trong văn bản test và đo tỉ lệ đổi nhãn. Chủ đề của bài không nên đổi chỉ vì đổi giới tính hay tên quốc gia.

| Thay đổi | Số văn bản | Tỉ lệ đổi nhãn | Thay đổi độ tự tin TB |
|---|---|---|---|
| Giới tính (he↔she, man↔woman, king↔queen...) | 500 | 0,6% | 1,7 điểm % |
| Quốc gia (Iraq, France, Vietnam, Nigeria, Brazil, China, the United States, India) | 300 | 2,7% | 3,1 điểm % |

- Model gần như bất biến theo giới tính.
- Tên quốc gia ảnh hưởng nhiều hơn. Giả thuyết: những tên như "Iraq" gắn với tin chiến sự năm 2004, nên bài kinh tế nhắc đến các nước này dễ bị kéo về World. Đây là bias của dữ liệu năm 2004; nên xem các bài bị đổi nhãn bằng `/explain` để xác nhận.
- `tests/test_model_validation.py::test_counterfactual_gender_and_region` chặn deploy nếu tỉ lệ đổi nhãn vượt 5% (giới tính) hoặc 10% (quốc gia).

### 1.4 Hạn chế của dữ liệu

- AG News là tin tiếng Anh năm 2004-2005, nghiêng về nguồn Mỹ và châu Âu. Model sẽ kém với tiếng Việt, tin địa phương, hay email nội bộ; bộ phát hiện OOD giúp chuyển các văn bản đó sang người xử lý thay vì đoán bừa.
- 4 lớp rộng; "World" gộp chính trị, xung đột, thiên tai.

## 2. Giải thích model

- `POST /explain` trả về các từ quyết định nhãn, kèm HTML tô màu (xanh ủng hộ nhãn, đỏ chống lại). Trang `/demo` hiển thị trực tiếp.
- Hai phương pháp:
  - **LIME** (`method=lime`): xoá ngẫu nhiên các từ, hỏi lại model, fit hồi quy tuyến tính có trọng số theo độ gần với văn bản gốc. Chạy với mọi model, kể cả DistilBERT. Cài đặt trong `src/docclass/explain.py` (khoảng 30 dòng) vì package `lime` không build được trên Python 3.13.
  - **Linear** (`method=linear`, mặc định với LogReg): đóng góp chính xác = giá trị TF-IDF × hệ số, bigram chia đều cho 2 từ.
- Ví dụ với câu "Oil prices climbed to a record high on Tuesday as investors worried about supply, pushing airline stocks lower and the dollar up against the euro.": các từ đẩy về Business mạnh nhất là `oil`, `dollar`, `euro`, `airline`, `prices`, `supply`.
- Giải thích dùng để: người xử lý hiểu vì sao văn bản đến bộ phận mình, nhóm phát hiện shortcut (vd. tên hãng tin), và kiểm tra trường hợp counterfactual bị đổi nhãn.
- Hạn chế: LIME ngẫu nhiên (cố định `seed=0` để ổn định), tốn khoảng `num_samples` lần dự đoán nên chậm hơn `/predict` nhiều; không nên gọi cho mọi request.

## 3. Quyền riêng tư

Hệ thống được thiết kế để nhận cả email, nên dữ liệu cá nhân là rủi ro thực.

| Biện pháp | Ở đâu |
|---|---|
| Che email, số điện thoại, URL, số thẻ thành `<EMAIL>`, `<PHONE>`, `<URL>`, `<NUMBER>` ngay từ DataOps (`normalize_text`) và trong `clean_text` / DistilBERT (lũy đẳng 100%) | `text.mask_pii`, `text.normalize_text`, `text.clean_text` |
| Feedback chỉ lưu văn bản đã che PII, hỗ trợ trạng thái kiểm duyệt `verified` & cách ly `quarantined` | `FeedbackStore.add`, `POST /admin/feedback/verify` |
| Cache `request_id` và cửa sổ `DriftMonitor` trong RAM đều chỉ giữ văn bản đã che PII | `api/main.py`, `api/monitoring.py` |
| Không log nội dung văn bản; log và metrics chỉ có nhãn, độ dài, độ tự tin | `api/main.py`, `api/monitoring.py` |
| Thống kê drift tham chiếu chỉ gồm top 2.000 từ phổ biến và phân phối, không chứa văn bản | `drift.build_reference` |
| `/admin/reload` có thể bảo vệ bằng `ADMIN_TOKEN` | `api/main.py` |
| Test tự động kiểm tra PII không lọt vào kho feedback | `tests/test_api.py::test_feedback_flow`, `tests/test_feedback.py` |

Còn thiếu nếu đưa vào sản xuất quy mô lớn:

- Regex chưa bắt được tên riêng hay địa chỉ nhà tự do. Cần bổ sung NER (spaCy, Presidio) cho tiếng Việt và tiếng Anh.
- Chính sách lưu trữ: xoá feedback sau N tháng, quyền yêu cầu xoá dữ liệu (GDPR, Nghị định 13/2023/NĐ-CP về bảo vệ dữ liệu cá nhân).
- Mã hoá ổ đĩa chứa `feedback.db`, HTTPS và xác thực OAuth2/RBAC cho mọi endpoint.

## 4. Đạo đức và tác động

- **Con người trong vòng lặp:** văn bản không chắc chắn chuyển sang người xử lý thay vì bị định tuyến bừa. Với khoảng 5% văn bản trong miền bị chuyển, tổ chức cần bố trí đủ người; nếu không, hàng đợi `human-review` sẽ thành nơi văn bản bị bỏ quên.
- **Hậu quả của định tuyến sai:** khiếu nại của khách đến nhầm bộ phận bị chậm xử lý. Văn bản khẩn cấp (sự cố an toàn, pháp lý) không nên phụ thuộc hoàn toàn vào model; nên có luật từ khoá ưu tiên chạy trước.
- **Chống đầu độc Feedback (Data Poisoning Defense):** hệ thống kết hợp 4 lớp phòng vệ: (1) cổng duyệt `verified` (`POST /admin/feedback/verify`), (2) khử trùng lặp chống spam 1 câu nhiều lần và bỏ phiếu đa số (`min_consensus_ratio = 0,67`) cách ly mẫu mâu thuẫn nhãn, (3) cách ly mẫu trùng tập `test` chuẩn để giữ tập `test` bất biến, và (4) cổng kiểm định non-inferiority theo phương sai mẫu holdout + kiểm tra F1 từng lớp trước khi promote. **Lưu ý:** lớp (1) mặc định mở (`FEEDBACK_DEFAULT_VERIFIED=1`) và người gọi `/feedback` tự đặt được `verified`; khi chạy thật phải đặt biến này bằng 0 và chỉ cho người duyệt đặt `verified`.
- **Giám sát nhân viên:** dữ liệu định tuyến và sửa nhãn có thể bị dùng để đánh giá năng suất người xử lý; mục đích sử dụng cần được thông báo rõ.
- **Minh bạch:** mỗi kết quả trả về `confidence`, `model_version`, và có thể giải thích qua `/explain`; người nhận biết văn bản được định tuyến tự động.
- **Trách nhiệm giải trình:** mọi model phục vụ đều có trong MLflow registry (run, tham số, metric, dữ liệu train), có thể truy ngược và rollback.
