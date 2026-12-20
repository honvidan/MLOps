# Thực nghiệm: phân loại AG News (TF-IDF + LogReg và DistilBERT)

Tài liệu này ghi lại các lần chạy pipeline, kết quả và nhận xét. Số liệu lấy từ output notebook
`notebooks/train_distilbert_colab.ipynb` (Colab) và `reports/model_comparison.md` do stage `select` sinh ra.

## 1. Thiết lập

### Dữ liệu

| Hạng mục | Giá trị |
|---|---|
| Nguồn | AG News (CSV `mhjabreel/CharCnn_Keras`), 4 lớp cân bằng: World, Sports, Business, Sci/Tech |
| Bản thô | 120.000 train · 7.600 test |
| Làm sạch (chỉ phía train) | Bỏ 105 bài mâu thuẫn nhãn, 263 bài trùng, 32 bài trùng với test (leakage) |
| Chia | **107.640 train** · **11.960 validation** (10% train, phân tầng, seed 42) · **7.600 test chuẩn** (giữ nguyên, `preserve_test: true`) |
| Độ dài (token ước tính) | trung vị 48 · p95 68 · p99 91 · dài nhất 230. Chỉ 0,18% số bài dài hơn 128 token |

### Mô hình và siêu tham số

| | Baseline | DistilBERT (champion) |
|---|---|---|
| Biểu diễn | TF-IDF 1–2 gram, `max_features` 300.000, `min_df` 2, `sublinear_tf` | `distilbert-base-uncased` (6 lớp, hidden 768), fine-tune toàn bộ |
| Bộ phân loại | Logistic Regression, `C` = 8 | Lớp phân loại 768 → 4 |
| Huấn luyện | – | 2 epoch, batch 32, AdamW lr 5e-5, weight decay 0,01, warmup 10%, fp16 |
| Độ dài đầu vào | – | `max_length` 256, cắt head + tail (75% / 25%) |
| Hậu xử lý | – | Temperature Scaling trên validation |
| Seed | 42 | 42 |

### Môi trường

Google Colab, GPU **Tesla T4**, `torch 2.14.1+cu130`, thư viện theo `requirements.txt`. Baseline train và đo trên CPU của máy Colab.

Đo lại latency trên CPU (stage `select`, `rebenchmark_on_select: true`): MacBook Pro (Mac15,7), chip **Apple M3 Pro**, 12 nhân CPU (6 hiệu năng + 6 tiết kiệm điện), **36 GB RAM**, macOS 27.3, Python 3.13.16, `torch 2.16.0` (bản PyPI, 6 luồng intra-op). Ép CPU bằng biến môi trường `INFERENCE_DEVICE=cpu` (đọc trong `model_io.load_model`) để không dùng MPS.

### Metric

- **Chọn mô hình:** macro-F1 trên toàn bộ validation (11.960 bài).
- **Báo cáo trên test:** accuracy, macro-F1, F1 từng lớp.
- **Calibration:** ECE (15 bin).
- **Từ chối / OOD:** OOD AUROC, FPR@95 (tỷ lệ văn bản OOD lọt qua khi giữ 95% văn bản trong miền), coverage và selective accuracy ở ngưỡng OOD đã chọn. Bộ OOD gồm 8 nhóm văn bản ngoài miền trong `src/docclass/resources/ood_samples.txt`.
- **Vận hành:** latency p50 / p95 cho 1 văn bản (`batch_size=1`, có warm-up), throughput, kích thước mô hình.

## 2. Kết quả chính (code hiện tại, chạy ngày 20/12/2026)

| Model | Val macro-F1 | Test accuracy | Test macro-F1 | ECE | Temperature | OOD AUROC | FPR@95 | Coverage | Selective acc. | p50 / p95 (ms) | Throughput (bài/s) | Train (s) | Kích thước (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0,9215 | 0,9196 | 0,9194 | 0,0141 | 1,00 | **0,952** | **0,328** | 0,950 | 0,940 | **1,0 / 1,2** (CPU Colab) | **6.114** | **76** | **21,9** |
| **DistilBERT** | **0,9443** | **0,9428** | **0,9428** | **0,0069** | 1,26 | 0,883 | 0,466 | 0,954 | **0,962** | 7,9 / 10,1 (GPU T4) | 177 | 644 | 268,6 |

Champion là **DistilBERT**, kể cả sau khi đo lại latency trên CPU (xem bên dưới). Cả hai mô hình train trên cùng 107.640 bài (`data_symmetry`: đối xứng).

### Latency trên CPU (đo lại khi chọn champion)

Cột latency và throughput ở bảng trên lấy từ lúc train trên Colab. API chạy trên CPU (`Dockerfile`), nên stage `select` được chạy lại trên CPU với `rebenchmark_on_select: true` (256 bài test, `batch_size=1`, 3 lần warm-up, 30 lần đo; throughput đo theo lô 64 bài). Máy đo ghi ở mục 1. Chạy 2 lần liên tiếp:

| Model | Thiết bị | Lần 1: p50 / p95 (ms) | Lần 2: p50 / p95 (ms) | Throughput (bài/s) | Ngân sách p95 |
|---|---|---|---|---|---|
| TF-IDF + LogReg | CPU M3 Pro | 0,24 / 0,33 | 0,24 / 0,34 | 18.990 / 18.950 | 300 ms |
| DistilBERT | CPU M3 Pro | 11,1 / 21,3 | 10,9 / 20,6 | 68,8 / 69,5 | 300 ms |
| DistilBERT (tham khảo) | GPU T4 | 7,9 / 10,1 | – | 177 | 50 ms (CUDA) |

Hai lần đo chênh nhau dưới 4%. DistilBERT trên CPU chậm khoảng 2 lần so với GPU T4 nhưng vẫn thấp hơn nhiều so với ngân sách 300 ms, nên giữ vai trò champion (registry: distilbert v1 `@champion`, baseline v2 `@challenger`, không đổi). `reports/model_comparison.md` ghi kết quả lần 2. p95 gần gấp đôi p50, có thể do macOS đưa một số lần chạy sang nhân tiết kiệm điện. Máy chủ x86 phổ thông chạy Docker sẽ chậm hơn M3 Pro, nên khi triển khai cần đo lại trên máy đích.

Với 7.600 bài test, khoảng tin cậy 95% của accuracy vào khoảng **±0,5 điểm**. DistilBERT cao hơn baseline **2,3 điểm**, vượt mức nhiễu này. Chưa làm kiểm định cặp (McNemar).

### F1 từng lớp của DistilBERT (test)

| Lớp | Precision | Recall | F1 | Tỷ lệ `unknown` |
|---|---|---|---|---|
| World | 0,9589 | 0,9447 | 0,9517 | 3,5% |
| Sports | 0,9843 | 0,9874 | **0,9858** | 1,2% |
| Business | 0,9175 | 0,9126 | **0,9150** | 6,6% |
| Sci/Tech | 0,9110 | 0,9263 | 0,9186 | 7,2% |

Chênh lệch recall lớn nhất giữa các lớp là 0,0747. Business và Sci/Tech là hai lớp yếu nhất và bị đẩy sang `unknown` nhiều nhất. Điều này khớp với việc hai chủ đề chồng lấn nhau (tin về công ty công nghệ, cổ phiếu công nghệ). Báo cáo đầy đủ theo lớp và theo nguồn tin: `reports/fairness.md`.

### Theo nguồn tin và kiểm tra counterfactual (DistilBERT, test)

| Nguồn | Số bài | Accuracy | Macro-F1 | Tỷ lệ `unknown` | Lệch so với tổng |
|---|---|---|---|---|---|
| Reuters | 783 | 0,9566 | 0,9491 | 3,6% | +1,4 điểm |
| AP | 537 | 0,9665 | 0,9176 | 2,2% | +2,4 điểm |
| AFP | 199 | 0,9397 | 0,9230 | 6,5% | −0,3 điểm |
| Yahoo / hãng khác | 82 | 0,9634 | 0,9116 | 0,0% | +2,1 điểm |
| Không ghi nguồn | 5.999 | 0,9387 | 0,9386 | 4,9% | −0,4 điểm |

Không nguồn nào lệch quá ngưỡng cảnh báo 5 điểm. Bài có ghi hãng tin (Reuters, AP) được đoán đúng nhiều hơn một chút. Điều này có thể do mô hình dùng tên hãng làm tín hiệu phụ, hoặc do tỷ lệ chủ đề của mỗi hãng khác nhau. Các nhóm nhỏ (AFP 199 bài, Yahoo 82 bài) có sai số lớn.

Counterfactual: khi thay từ chỉ giới tính trong 500 bài, chỉ 0,2% số bài đổi nhãn. Khi thay tên vùng miền trong 300 bài, 1,0% số bài đổi nhãn. Mô hình nhạy với vùng miền hơn, điều này hợp lý vì địa danh là tín hiệu thật của lớp World.

## 3. So sánh hai phiên bản code (ablation)

Phiên bản 1 là code ngày 08/12. Phiên bản 2 là code sau commit `3b0bb16` (15/12): `max_length` 128 → 256 có cắt head + tail, thêm Temperature Scaling, chấm validation trên 100% thay vì 2.000 bài, giữ nguyên 7.600 bài test, mở rộng bộ OOD lên 8 nhóm.

| DistilBERT | Phiên bản 1 | Phiên bản 2 | Nhận xét |
|---|---|---|---|
| Test accuracy | 0,9445 (7.599 bài) | 0,9428 (7.600 bài) | −0,17 điểm, khoảng 13 bài, nằm trong sai số |
| Val macro-F1 | 0,9494 (2.000 bài) | 0,9443 (11.960 bài) | Không so trực tiếp được: khác tập chấm |
| **ECE** | 0,0220 | **0,0069** | **Giảm hơn 3 lần nhờ Temperature Scaling (T = 1,26)** |
| OOD AUROC | 0,894 | 0,883 | Không so trực tiếp được: khác bộ OOD |
| Coverage / selective acc. | 0,955 / 0,963 | 0,954 / 0,962 | Gần như không đổi |
| Latency p95 (GPU) | 5,7–6,8 ms | 10,1 ms | Cách đo mới có warm-up, chưa đủ cơ sở kết luận |

Nhận xét:

1. **Temperature Scaling có tác dụng rõ nhất.** DistilBERT từ chỗ quá tự tin (ECE cao hơn baseline) chuyển sang được hiệu chỉnh tốt hơn baseline. Điều này quan trọng vì ngưỡng `unknown` dựa trên xác suất.
2. **`max_length` 256 không cải thiện độ chính xác**, đúng như dự đoán từ thống kê dữ liệu (99,8% số bài ngắn hơn 128 token). Giá trị 256 chỉ có ích khi gặp văn bản dài bất thường lúc chạy thật.
3. Số đo validation của phiên bản 2 thấp hơn nhưng **đáng tin hơn**, vì chấm trên toàn bộ validation.

## 4. Tính tái lập

Chạy lại phiên bản 1 trên Colab T4 ngày 20/12 (cùng code, cùng seed 42, cùng thư viện) cho **cùng kết quả đến 4 chữ số thập phân** với lần chạy 08/12 ở mọi chỉ số chất lượng (val macro-F1 0,9494, test accuracy 0,9445, OOD AUROC 0,894). Chỉ latency thay đổi (6,8 → 5,7 ms) vì phụ thuộc tải máy. Các nguồn ngẫu nhiên được cố định: chia dữ liệu (`random_state=42`), khởi tạo mô hình (`torch.manual_seed`), thứ tự batch (`np.random.default_rng`), mẫu đo OOD.

## 5. Hạn chế và việc còn lại

| Vấn đề | Trạng thái |
|---|---|
| Latency DistilBERT mới đo trên GPU, trong khi API chạy CPU (`Dockerfile`) | **Đã xong** (20/12/2026): p95 CPU 21,3 và 20,6 ms trên Apple M3 Pro, dưới ngân sách 300 ms, DistilBERT vẫn là champion. Xem mục 2 |
| DistilBERT phát hiện OOD kém hơn baseline (FPR@95 0,47 so với 0,33). Luật chọn champion chưa xét OOD | Cần bổ sung điều kiện OOD vào cổng chọn |
| Không nạp được DistilBERT từ registry trên máy không có CUDA: `python_model.pkl` (268 MB) chứa cả mô hình với tensor trên CUDA, nên `mlflow.pyfunc.load_model("models:/agnews-classifier@champion")` lỗi khi unpickle. API mặc định đọc `models/champion.json` nên không bị ảnh hưởng; `MLFLOW_MODEL_URI` thì có | Cần sửa `DistilBertPyfunc` để không pickle `clf`, rồi log lại model (không cần train lại) |
| `tests/test_api.py::test_predict_out_of_domain` fail khi champion là DistilBERT: chuỗi vô nghĩa được đoán `Sci/Tech` với độ tự tin 0,97. DistilBERT không có kiểm tra tỷ lệ OOV theo từ vựng như TF-IDF. Pass khi `MODEL_NAME=baseline` | Cần thêm tín hiệu OOD cho DistilBERT hoặc sửa test |
| Bộ OOD chỉ khoảng 60 câu, nên AUROC dao động lớn | Nên mở rộng bằng dữ liệu thật (ví dụ các nhóm 20 Newsgroups không trùng chủ đề AG News) |
| Mỗi cấu hình mới chạy 1 seed | Nên chạy 3 seed, báo cáo trung bình ± độ lệch chuẩn |
| Chưa có kiểm định cặp giữa hai mô hình | Thêm McNemar hoặc bootstrap |
| Chưa so sánh BERT-base, RoBERTa trong cùng pipeline | Cần tách chỗ lưu mô hình theo checkpoint |
| Chưa có phân tích lỗi thủ công trên các bài DistilBERT đoán sai | Cần làm |
| Chưa có biểu đồ (ma trận nhầm lẫn, reliability diagram, đường cong ROC cho OOD) | Cần thêm script vẽ |

## 6. Cách tái hiện

```bash
# Trên Colab T4: mở notebooks/train_distilbert_colab.ipynb, Runtime → Run all
# Trên máy local, sau khi giải nén agnews_results.zip vào repo:
INFERENCE_DEVICE=cpu python -m docclass.champion   # với rebenchmark_on_select: true; ép CPU để không dùng MPS/CUDA
INFERENCE_DEVICE=cpu python -m docclass.fairness
dvc commit train_baseline train_distilbert select fairness
```
