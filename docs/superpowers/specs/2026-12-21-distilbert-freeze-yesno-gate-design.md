# Thiết kế: DistilBERT đóng băng một phần + cổng YES/NO dừng sớm

Ngày: 21/12/2026 · Trạng thái: chờ duyệt bản cuối

## 1. Mục đích

Hai thay đổi trên mô hình chính (DistilBERT) của hệ thống phân loại AG News:

1. **Đóng băng một phần thân DistilBERT** để không làm mất các đặc trưng đã học khi pretrain. Hiện tại mô hình
   fine-tune toàn bộ 66,96 triệu tham số (`fine_tune` trong `src/docclass/transformer.py`, không có chỗ nào đặt
   `requires_grad=False`). Lần retrain nào cũng làm thân mạng trôi thêm một chút.
2. **Phân loại YES/NO trước, 4 nhãn sau.** YES = văn bản thuộc một trong 4 loại World, Sports, Business, Sci/Tech.
   NO = mọi thứ khác. Văn bản NO dừng ngay, trả `unknown`. Văn bản YES mới được phân vào 4 nhãn.

Lý do của thay đổi 2: hiện tại `unknown` chỉ được suy ra từ độ tự tin của đầu 4 nhãn (`OODDetector.decide` trong
`src/docclass/ood.py`). DistilBERT chưa từng được dạy "thế nào là NO". Kết quả: chuỗi vô nghĩa bị đoán `Sci/Tech`
với độ tự tin 0,97, FPR@95 = 0,47 (baseline 0,33), và `tests/test_api.py::test_predict_out_of_domain` fail khi
DistilBERT là champion. AG News chỉ có đúng 4 nhãn, không có lớp NO, nên phải thêm dữ liệu NO từ ngoài.

## 2. Mục tiêu, không phải mục tiêu, điều phải tránh

**Mục tiêu**
- Embeddings và lớp 1–3 của DistilBERT giữ nguyên trọng số pretrained trong suốt quá trình train và retrain.
- Một mô hình duy nhất, một lần chạy thân DistilBERT cho mỗi văn bản; NO thì không chạy đầu 4 nhãn.
- Giảm FPR@95 trên bộ OOD độc lập so với mô hình hiện tại (0,47), giữ test macro-F1 gần mức hiện tại (0,943).
- Cấu hình được hoàn toàn qua `params.yaml`; tắt hết thì hành vi giống hệt mô hình hiện tại.

**Không phải mục tiêu**
- Không thêm cổng YES/NO cho baseline TF-IDF.
- Không đổi luật chọn champion (`select` vẫn theo val macro-F1 và ngân sách latency).
- Không cho phép người dùng gửi feedback nhãn "NO" (feedback vẫn chỉ nhận 4 nhãn).

**Điều phải tránh (làm được mà vẫn là thất bại)**
- Train hoặc chọn ngưỡng bằng `src/docclass/resources/ood_samples.txt`. Bộ này là thước đo độc lập; dùng nó để
  train thì mọi số OOD báo cáo đều vô nghĩa.
- Dữ liệu NO trùng hoặc gần trùng với bài AG News (train, val, test): sẽ dạy bài trong miền thành NO.
- Mô hình mới không nạp được trên máy chỉ có CPU (lỗi hiện có: `python_model.pkl` chứa tensor CUDA).

## 3. Ràng buộc

- Train trên Colab T4 bằng `notebooks/train_distilbert_colab.ipynb`; đo latency lại trên CPU bằng `select`
  với `rebenchmark_on_select: true` và `INFERENCE_DEVICE=cpu`.
- Pipeline DVC phải chạy được từ đầu (`dvc repro`) và `make ci-pipeline` với DistilBERT tí hon (2 lớp, 64 chiều).
- Không tải gì lúc phục vụ: dữ liệu NO chỉ dùng lúc train.
- Ngân sách latency CPU p95 300 ms vẫn áp dụng (hiện tại 20,6 ms).

## 4. Các cách đã cân nhắc

| | Cách | Đánh đổi | Kết luận |
|---|---|---|---|
| Đóng băng | A. Khoá cố định embeddings + N lớp dưới | Đơn giản, bảo đảm giữ đặc trưng; có thể mất chút độ chính xác | **Chọn**, N = 3 |
| | B. Hai giai đoạn: chỉ train đầu ra trước, rồi mở lớp trên | Tránh gradient xấu từ đầu ra ngẫu nhiên lúc đầu | **Chọn, ghép với A** |
| | C. Không khoá, lr giảm dần theo tầng | Thường chính xác nhất, nhưng không bảo đảm giữ nguyên | Loại: trái mục đích |
| | LoRA/adapter | Thêm thư viện `peft`, sửa lưu/nạp/pyfunc | Loại: nặng so với mục đích |
| YES/NO | A. Một mô hình, đầu YES/NO dùng chung thân, dừng sớm khi NO | Một mô hình trong registry, latency gần như không đổi | **Chọn** |
| | B. Hai mô hình nối tiếp | Thay riêng từng mô hình được; thêm một bộ champion/retrain | Loại |
| | C. Train YES/NO xong rồi mới train 4 nhãn | Lần train sau ghi đè lớp trên của lần trước | Loại: gây chính "mất feature" cần tránh |

## 5. Kiến trúc

```
văn bản → tokenizer (đầu 75% + cuối 25%, 256 token)
        → DistilBERT: embeddings [khoá] → lớp 1–3 [khoá] → lớp 4–6 [train] → vector [CLS] 768
        → đầu YES/NO: Linear 768→768, ReLU, Dropout 0,2, Linear 768→1, sigmoid → P(YES)
              P(YES) < ngưỡng_cổng → label "unknown", dừng (không chạy đầu 4 nhãn)
              P(YES) ≥ ngưỡng_cổng → đầu 4 nhãn: pre_classifier 768→768 → classifier 768→4, chia T
                                    → độ tự tin < ngưỡng cũ → "unknown" (lớp chặn phụ, giữ như hiện nay)
                                    → còn lại → nhãn có xác suất cao nhất
```

Số tham số: khoá khoảng 45,1 triệu (embeddings 23,8 + lớp 1–3 21,3), train khoảng 22,5 triệu
(lớp 4–6 21,3 + đầu 4 nhãn 0,59 + đầu YES/NO 0,59).

**Cách hiện thực (quyết định của người thiết kế, người làm có thể đổi chi tiết nhưng giữ hành vi):**
- Giữ `DistilBertForSequenceClassification` làm phần thân + đầu 4 nhãn, để `save_pretrained`/`from_pretrained`
  vẫn dùng được. Đầu YES/NO là một `nn.Module` riêng, lưu thành `gate_head.pt` cạnh checkpoint; `labels.json`
  thêm khoá `gate` (có hay không, ngưỡng cổng, cấu hình đóng băng).
- Forward dùng chung: gọi `model.distilbert(...)` lấy hidden state một lần, rồi đưa vector `[CLS]` vào hai đầu
  (tái hiện đúng `pre_classifier` → ReLU → dropout → `classifier` của HF cho đầu 4 nhãn).
- **Tương thích ngược:** thư mục mô hình không có `gate_head.pt` (mô hình hiện tại, mô hình tí hon cũ) nạp và chạy
  đúng như hôm nay.
- `predict_proba` giữ nguyên ý nghĩa (xác suất 4 nhãn cho mọi văn bản) vì `evaluate`, `fairness`, `explain`,
  `retrain`, drift đều dùng nó. Thêm `predict_in_domain(texts) -> P(YES)` và một hàm dự đoán có cổng dùng cho
  `Predictor`, hàm này chỉ chạy đầu 4 nhãn cho các dòng YES.

## 6. Đóng băng và lịch train

- **Khoá:** `distilbert.embeddings` và `distilbert.transformer.layer[0:N]` đặt `requires_grad=False` và để ở chế độ
  `eval()` suốt quá trình train (không dropout, đặc trưng cố định). Nếu N ≥ số lớp của mô hình (mô hình tí hon có
  2 lớp) thì khoá hết các lớp, không báo lỗi.
- **Giai đoạn 1 (`head_warmup_epochs`, mặc định 0,5 epoch):** khoá cả 6 lớp, chỉ train hai đầu, lr `head_lr`
  (mặc định 1e-3, quyết định của người thiết kế).
- **Giai đoạn 2 (phần còn lại của `epochs`):** mở lớp N+1…6, train cùng hai đầu với lr `lr` (5e-5), warmup 10% rồi
  giảm tuyến tính, cắt gradient 1,0, fp16 trên CUDA như hiện nay. Optimizer chỉ nhận tham số có `requires_grad`.
- **Hàm mất mát:** `CE_4nhãn` chỉ tính trên dòng YES + `gate_loss_weight × BCE_cổng` trên mọi dòng. BCE dùng
  `pos_weight` để cân bằng số dòng YES và NO (quyết định của người thiết kế).
- **Checkpoint tốt nhất:** theo tổng val loss (4 nhãn trên val YES + cổng trên val YES và val NO), như cơ chế
  `best_state` hiện có.
- **Hiệu chỉnh:** Temperature Scaling cho đầu 4 nhãn trên val YES, như hiện nay.
- **Ngưỡng cổng:** chọn trên val YES để giữ `eval.ood_target_coverage` (95%) bài trong miền, cùng giao thức với
  ngưỡng hiện tại (`choose_threshold`). Không dùng NO để chọn ngưỡng.

## 7. Dữ liệu NO

- Stage DVC mới `prepare_negatives` (sau `download`, trước `validate`): tạo `data/processed/negatives/train.csv`
  và `val.csv` (cột `text`, `source`), tỷ lệ val 10%, seed 42.
- **Chia nhóm với bộ chấm OOD (đã chốt 21/12/2026).** `ood_samples.txt` có 8 nhóm. Dữ liệu NO **được** có các loại
  thuộc nhóm 1 (ẩm thực), 4 (giao tiếp văn phòng/IT), 7 (chăm sóc khách hàng), 8 (đa ngôn ngữ, chuỗi nhiễu), nhưng
  phải là văn bản khác, lấy từ nguồn khác. Nhóm 2 (y tế), 3 (pháp lý), 5 (mã nguồn/log), 6 (văn học/đời sống) giữ
  **"chưa thấy"**: tập NO không được có các loại này.
- **Nguồn:** công thức nấu ăn, đánh giá sản phẩm, email và tin nhắn văn phòng, hội thoại chăm sóc khách hàng, văn
  bản không phải tiếng Anh, chuỗi ngẫu nhiên do code sinh, và các nhóm 20 Newsgroups không trùng 4 chủ đề AG News
  cũng không thuộc loại "chưa thấy". Tổng 20–30 nghìn câu.
- **Chèn từ khoá chủ đề (chống lừa bằng từ khoá).** Một phần tập NO train (đề xuất 20%) được chèn 1–6 từ khoá đặc
  trưng của 4 chủ đề (ví dụ tech, football, stock, election) vào đầu, giữa hoặc cuối câu; nhãn vẫn là NO. Lý do:
  ngày 21/12 phát hiện chỉ cần thêm chữ "tech" vào một câu công thức nấu ăn là cả DistilBERT (83%) lẫn baseline
  đều gán Sci/Tech. Tập val NO giữ cả bản sạch lẫn bản đã chèn để đo riêng.
- Làm sạch bằng cùng `clean_text` + `mask_pii` như `prepare`; độ dài trong khoảng `validate.min_chars`–`max_chars`.
- **Kiểm tra bắt buộc** (thêm vào `validation.py`, FAIL thì dừng pipeline):
  - trùng nguyên văn hoặc gần trùng với AG News train/val/test = 0;
  - trùng với `ood_samples.txt` = 0 (nguyên văn và gần trùng);
  - không có loại văn bản nào thuộc các nhóm "chưa thấy" của `ood_samples.txt` (xem phần chia nhóm ở trên);
  - không nguồn nào chiếm quá 40% tập NO;
  - một tập con chuỗi ngẫu nhiên do code sinh (ký tự, từ vô nghĩa), có seed.
- `train_distilbert` thêm `data/processed/negatives` vào deps; `train_rows` (kiểm tra đối xứng) vẫn đếm dòng YES.

## 8. Phục vụ (API) và retrain

- `Predictor.predict`, thứ tự quyết định: `empty_text` → `not_in_domain` (P(YES) < ngưỡng cổng, mới) →
  `high_oov_ratio` (chỉ baseline) → `low_confidence` → nhãn.
- Phản hồi khi cổng nói NO (quyết định của người thiết kế, để "dừng" thật sự): `label="unknown"`,
  `route_to="human-review"`, `is_out_of_domain=true`, `ood_reason="not_in_domain"`, `predicted_class=null`,
  `top_k=[]`, `confidence` = P(YES). Thêm trường mới `p_in_domain` cho mọi phản hồi (null với baseline).
  `api/schemas.py`: `predicted_class` thành `str | None`.
- `/model/info` và Prometheus: thêm ngưỡng cổng; bộ đếm OOD theo lý do đã có sẵn nhãn `reason`.
- **Retrain `from_scratch`:** train lại cả hai đầu từ `distilbert-base-uncased` với toàn bộ YES và NO.
- **Retrain incremental:** dùng cùng cấu hình đóng băng; nạp lại cả `gate_head.pt` từ champion; replay thêm một
  mẫu NO phân tầng theo `source` (cùng tỷ lệ YES/NO như lúc train) để cổng không trôi. Feedback vẫn chỉ là YES.
- **Registry:** sửa `DistilBertPyfunc` để không pickle `clf` (chỉ nạp trong `load_context`), nên mô hình đăng ký
  mới nạp được trên CPU. Pyfunc trả thêm cột `p_in_domain`.

## 9. Tham số mới (`params.yaml`, mục `distilbert`)

```yaml
  freeze_embeddings: true
  freeze_layers: 3            # 0 = fine-tune toàn bộ như trước, 6 = khoá cả thân
  head_warmup_epochs: 0.5     # giai đoạn 1; 0 = bỏ giai đoạn 1
  head_lr: 1.0e-3
  gate: true                  # false = không có đầu YES/NO, hành vi như trước
  gate_loss_weight: 1.0
```

Thêm mục `negatives` (danh sách nguồn, số câu tối đa mỗi nguồn, `val_size`, `seed`). `params.cpu.yaml` và
`params.ci.yaml` cập nhật tương ứng (CI: ít câu NO, mô hình tí hon).

## 10. Đo lường và chấp nhận

- Metric mới ghi vào `metrics_distilbert.json`, MLflow và `model_comparison.md`: `gate_val_auroc` (val YES với
  val NO), `gate_threshold`, `trainable_params`, `frozen_params`, `freeze_layers`.
- Metric OOD hiện có (`ood_auroc`, `ood_fpr95`, `ood_detection_rate`) tính với điểm trong miền = P(YES) khi mô hình
  có cổng, vẫn trên `ood_samples.txt`. Thêm FPR@95 theo từng nhóm, và tách hai con số: trên các nhóm "đã thấy"
  (cùng loại với dữ liệu NO) và trên các nhóm "chưa thấy". Con số chính để báo cáo là nhóm "chưa thấy".
- Baseline không có cổng và không thấy dữ liệu NO, nên so sánh OOD giữa hai mô hình không còn đối xứng; ghi rõ
  điều này trong `model_comparison.md` và `EXPERIMENTS.md`.
- `docs/EXPERIMENTS.md`: bảng so sánh "fine-tune toàn bộ (run `e7fdf52e`)" với "khoá N=3 + cổng" (F1, ECE, OOD,
  thời gian train, latency CPU). README mục 6 cập nhật số mới.
- **Chấp nhận khi:** toàn bộ pytest pass (kể cả `test_predict_out_of_domain` với DistilBERT là champion); test mới
  cho thấy embeddings và lớp 1–3 không đổi sau train; nạp được từ `models:/agnews-classifier@champion` trên CPU;
  `dvc repro` và `make ci-pipeline` chạy hết; số liệu thật có trong `EXPERIMENTS.md`, kể cả khi kém hơn.
- **Test hồi quy chống lừa bằng từ khoá** (thêm vào `tests/`, chạy với champion có cổng): các câu sau phải ra
  `unknown`:
  - "Preheat the oven to 180 degrees, whisk two eggs with sugar and fold in the flour gently." kèm thêm " tech",
    " tech tech tech", " yes tech tech tech tech tech tech", " sport sport sport sport sport sport".
- **Metric mới `kw_attack_unknown_rate`:** chèn từ khoá chủ đề vào từng câu của `ood_samples.txt` (chỉ để chấm,
  không dùng để train), báo cáo tỉ lệ ra `unknown`, tách nhóm "đã thấy" và "chưa thấy". So với mô hình hiện tại.

## 11. Còn để mở

### 11.1 Đã chốt
- Chia nhóm dữ liệu NO với bộ chấm OOD: cách "chia nhóm" (mục 7). Hai cách còn lại đã cân nhắc: giữ cả 8 nhóm
  "chưa thấy" (đo sạch nhất nhưng cổng có thể vẫn để lọt chuỗi vô nghĩa) và không giới hạn loại (số OOD bị thổi
  phồng vì bộ chấm giống dữ liệu train).
- Chèn từ khoá chủ đề vào dữ liệu NO và test hồi quy với câu công thức nấu ăn + "tech" (mục 7, mục 10).

### 11.2 Để người làm tự quyết
- Cách tổ chức code (lớp mới hay mở rộng `TransformerClassifier`), miễn giữ tương thích ngược ở mục 5.
- Phương pháp phát hiện gần trùng (ví dụ MinHash hoặc chuẩn hoá + băm) cho mục 7.
- Cách đặt tên cột và bố cục bảng trong báo cáo.
- Có dùng thêm các chuyên mục ngoài 4 lớp của kho AG gốc làm văn bản NO "khó" hay không: chỉ dùng nếu điều
  khoản cho phép (TensorFlow ghi "nghiên cứu, phi thương mại", Hugging Face ghi "chưa rõ") và đã bỏ các chuyên mục
  chồng lấn với 4 lớp; không chắc thì bỏ qua.
- Tỉ lệ câu NO được chèn từ khoá và danh sách từ khoá, miễn đo được bằng `kw_attack_unknown_rate`.
