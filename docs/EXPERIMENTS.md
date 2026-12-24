# Thực nghiệm và đánh giá

Tài liệu này tổng hợp các thí nghiệm của nhóm và đọc kết quả. **Kết luận chính: RoBERTa là champion** (test macro-F1 0,949), DistilBERT là challenger (0,943), TF-IDF + LogReg là mốc so sánh (0,919). Số liệu gốc nằm trong `reports/`, biểu đồ trong `reports/figures/`, mọi run baseline được log vào MLflow (experiment `agnews-classification-experiments`).

**Giao thức chung.** Mọi run học trên cùng tập train đã làm sạch (107.640 bài, hoặc tập con phân tầng với seed 42), chọn cấu hình theo **macro-F1 trên tập validation** (11.960 bài), sau đó mới báo cáo trên tập test chuẩn 7.600 bài. Tập test không dùng để chọn bất cứ thứ gì.

**Tái lập:**

```bash
export PYTHONPATH=src:.
python -m docclass.experiments    # 9 cấu hình + learning curve, khoảng 10 phút trên CPU 4 nhân
python -m docclass.figures        # vẽ lại toàn bộ biểu đồ + reports/figures_summary.json; cần models/ để có đủ ba model
python scripts/build_experiments_report.py   # notebook trình bày (cần nbformat, nbclient, ipykernel)
```

Bản trình bày dạng notebook, có bảng số và biểu đồ theo từng bước: [`notebooks/experiments_report.ipynb`](../notebooks/experiments_report.ipynb).

## 1. Chọn cấu hình baseline (9 run)

Thay đổi từng yếu tố quanh cấu hình gốc (1–2-gram, 300k đặc trưng, C = 8), không phải lưới đầy đủ: độ dài n-gram (1, 1–2, 1–3), số đặc trưng tối đa (100k, 300k, 500k) và hệ số điều chuẩn C của Logistic Regression (1, 4, 8, 16). Vì 500k đặc trưng chỉ chạy cùng 1–3-gram, hai yếu tố này không tách riêng được. Mọi so sánh ECE dưới đây dùng **ECE trên val** để không chọn theo test. Bảng đầy đủ: [`reports/experiments.md`](../reports/experiments.md).

![Chọn cấu hình baseline](../reports/figures/experiments_config.png)

**Đọc kết quả:**
- **Thêm bigram có ích nhất**: từ 1-gram lên 1–2-gram tăng khoảng 0,3–0,7 điểm val macro-F1 ở cùng C. Lên 1–3-gram với 500k đặc trưng gần như không thêm gì (0,9218 so với 0,9215) mà train lâu gần gấp đôi (82 s so với 44 s).
- **C nhỏ (C = 1) điều chuẩn quá mạnh**: F1 vẫn ổn nhưng xác suất bị nén, ECE trên val lên 0,076 (gấp khoảng 7 lần C = 8). C từ 4 đến 16 cho F1 gần như bằng nhau.
- **Cao nhất theo val là 1–2-gram 300k C = 4** (0,9221), hơn cấu hình đang dùng C = 8 (0,9215) đúng 0,0006 điểm. Mức chênh này nhỏ hơn nhiều so với dao động giữa các cấu hình lân cận. Ngược lại, C = 8 có **ECE trên val thấp hơn gần 3 lần** (0,010 so với 0,029). Hệ thống dùng độ tin cậy để quyết định tin nào tự định tuyến, tin nào chuyển người duyệt (ngưỡng OOD), nên nhóm giữ **C = 8** trong `params.yaml`: đổi 0,0006 điểm F1 lấy xác suất đáng tin hơn gần 3 lần.
- Cấu hình C = 8 chạy lại trong thí nghiệm này cho đúng số của lần chạy trên Colab (val 0,9215, test 0,9194, ECE 0,0141), tức là pipeline tái lập được.

## 2. Learning curve: dữ liệu và loại model

Baseline với cấu hình đang dùng, train trên 2.000 đến 107.640 bài. Các điểm RoBERTa và DistilBERT lấy từ những lần chạy thật, ghi nguồn trong [`reports/reported_runs.json`](../reports/reported_runs.json): DistilBERT có CPU 8.000 bài 1 epoch (GitHub Actions `retrain.yml`, run 50724674180) và Colab T4 đủ dữ liệu 2 epoch; RoBERTa chỉ có Colab T4 đủ dữ liệu 2 epoch, chưa train trên tập nhỏ.

![Learning curve](../reports/figures/learning_curve.png)

| Train | TF-IDF + LogReg | DistilBERT | RoBERTa |
|---|---|---|---|
| 2.000 bài | 0,846 | – | – |
| 8.000 bài | 0,886 | **0,910** (CPU, 1 epoch, 12 phút train) | – |
| 20.000 bài | 0,898 | – | – |
| 50.000 bài | 0,910 | – | – |
| 107.640 bài | 0,919 | 0,943 (Colab T4, 2 epoch, 11 phút train) | **0,949** (Colab T4, 2 epoch, 23 phút train) |

**Đọc kết quả:**
- Khi đủ dữ liệu, RoBERTa cao nhất: hơn DistilBERT 0,6 điểm và hơn baseline 3,0 điểm.
- Baseline vẫn tăng đều khi thêm dữ liệu nhưng chậm dần: từ 50k lên 108k chỉ thêm 0,9 điểm.
- **DistilBERT chỉ với 8.000 bài (0,910) đã ngang baseline dùng 50.000 bài (0,910)**. Lợi thế của transfer learning rõ nhất khi ít dữ liệu có nhãn, đúng với tình huống feedback mới về ít.
- Hai điểm DistilBERT khác cả số epoch lẫn phần cứng nên không nối thành đường; chúng chỉ cho thấy mức chất lượng ở hai đầu.
- Hệ quả cho vận hành: retrain theo lịch trên CPU vẫn có thể dùng DistilBERT với tập nhỏ (0,910 > baseline 0,886 ở cùng 8.000 bài), nhưng lần chạy đó **bị gate chặn** vì chỉ bắt được 43% văn bản ngoài miền (ngưỡng 50%). Vì vậy champion phải là model fine-tune đầy đủ trên GPU.

## 3. So sánh ba model trên cùng dữ liệu

![So sánh model](../reports/figures/model_comparison.png)

| Model | Vai trò | Val macro-F1 | Test macro-F1 | ECE | OOD AUROC | p95 / tin (CPU) |
|---|---|---|---|---|---|---|
| RoBERTa | **champion** | 0,949 | **0,949** | 0,007 | **0,975** | 39,0 ms |
| DistilBERT | challenger | 0,944 | 0,943 | 0,007 | 0,883 | 19,9 ms |
| TF-IDF + LogReg | mốc so sánh | 0,922 | 0,919 | 0,014 | 0,952 | 0,3 ms |

- RoBERTa hơn DistilBERT 0,6 điểm macro-F1 và hơn baseline 3,0 điểm, vẫn dưới ngân sách p95 300 ms nên được chọn làm champion. Đổi lại, nó chậm hơn DistilBERT khoảng 2 lần.
- RoBERTa phát hiện văn bản ngoài miền tốt nhất nhờ khoảng cách Mahalanobis tới 4 chủ đề. DistilBERT và baseline dùng độ tự tin: ở baseline, từ lạ không có trong từ điển TF-IDF làm độ tin cậy tụt rõ, còn DistilBERT vẫn tự tin với văn bản lạ.
- **Hai số F1 của DistilBERT:** 0,943 là bản đang dùng trong hệ thống (train 20/12). Bảng so sánh 8 model trên slide ghi 0,944 vì đó là một lần train lại (22/12). Kiểm định McNemar (p = 0,005) so RoBERTa với lần train lại này.

## 4. Mô hình nhầm ở đâu

![Confusion matrix baseline](../reports/figures/confusion_matrix_baseline.png)
![Confusion matrix DistilBERT](../reports/figures/confusion_matrix_distilbert.png)
![Confusion matrix RoBERTa](../reports/figures/confusion_matrix_roberta.png)

Các tỉ lệ ở ba ý đầu là của baseline:

- **Business và Sci/Tech nhầm lẫn nhiều nhất**: 7,4% tin Business bị đoán là Sci/Tech và 6,2% ngược lại. Đây là tin về công ty công nghệ (IPO của Google, kết quả kinh doanh của Amazon), nằm giữa hai chủ đề. Ví dụ phân tích từng bước ở bài test #3800 cho thấy baseline còn bị kéo về Business bởi mẫu mã cổ phiếu của Reuters "(GOOG.O: Quote, Profile, Research)".
- **Sports gần như không nhầm** (97,8% đúng): từ vựng thể thao rất riêng.
- World bị rải đều sang ba lớp còn lại (2,6–3,7%), vì tin thế giới hay chứa yếu tố kinh tế hoặc khoa học.
- **DistilBERT giảm nhầm lẫn ở mọi hàng**, rõ nhất ở World (đúng 94,5% so với 90,6%). Cặp Business và Sci/Tech vẫn là chỗ yếu nhất (6,7% và 5,3%), đúng như dự đoán vì đây là chồng lấn về chủ đề chứ không phải về từ vựng.
- **RoBERTa (champion) sai 386/7.600 bài, trong đó 203 bài là nhầm giữa Business và Sci/Tech** (6,1% và 4,6%). So với DistilBERT, RoBERTa đúng nhiều hơn ở World (95,8%), Sci/Tech (93,5%) và Business (91,7%); Sports ngang nhau (98,7%).

## 5. Độ tin cậy, tỉ lệ tự động và văn bản ngoài miền

![Reliability diagram](../reports/figures/reliability.png)

Đường gần với đường chéo nghĩa là "model nói 80% thì đúng khoảng 80%". Baseline hơi **thiếu tự tin** ở vùng 0,5–0,8 (đúng nhiều hơn mức nó báo), nhưng ECE tổng chỉ 0,014. DistilBERT có ECE thấp hơn (0,007) nhưng hơi **quá tự tin** ở vùng 0,5–0,7 (báo 55% mà chỉ đúng khoảng 49%); vùng này ít bài nên ảnh hưởng nhỏ lên ECE tổng. RoBERTa có ECE ngang DistilBERT (0,007), lệch nhiều nhất ở vùng dưới 0,5, nơi có rất ít bài.

![Coverage curve](../reports/figures/coverage.png)

Đường này trả lời câu hỏi vận hành: muốn tự động định tuyến bao nhiêu phần trăm tin và chấp nhận độ chính xác bao nhiêu. Ở ngưỡng OOD đang dùng (chọn trên val để giữ 95% tin), baseline tự định tuyến **95% tin với độ chính xác 94,0%**; 5% còn lại chuyển người duyệt. Muốn chính xác 97% thì chỉ tự động được khoảng 79% tin, muốn 98% thì còn khoảng 64%. DistilBERT ở ngưỡng của nó tự định tuyến **95% tin với độ chính xác 96,2%**; để đúng ít nhất 97% vẫn tự động được khoảng 92% tin, 98% thì khoảng 85%. Với cùng chất lượng, DistilBERT để lại ít việc hơn hẳn cho người duyệt.

RoBERTa ở ngưỡng đang dùng tự định tuyến **95,0% tin với độ chính xác 95,9%**, thấp hơn DistilBERT một chút, vì ngưỡng Mahalanobis loại tin lạ chứ không loại tin model phân vân giữa hai chủ đề. Nếu xếp theo độ tự tin thì RoBERTa tốt nhất: đúng ít nhất 97% vẫn tự động được khoảng 93% tin, 98% thì khoảng 87%. Ngưỡng Mahalanobis không cùng thang với độ tự tin nên biểu đồ không có chấm ngưỡng của RoBERTa.

![Phát hiện văn bản ngoài miền](../reports/figures/ood.png)

Đo trên bộ độc lập `ood_samples.txt` (8 nhóm, 58 câu) so với 1.000 bài test trong miền; bộ này không dùng để train hay chọn ngưỡng. Khi giữ 95% tin trong miền, RoBERTa bắt được 88% văn bản ngoài miền, baseline 67%, DistilBERT 53%. Ở ngưỡng API đang dùng, tỉ lệ bị gắn `unknown` là 86% (50/58 câu), 66% và 53%. RoBERTa bắt hết 5 nhóm; còn yếu ở mã nguồn/log (2/6 câu) và văn phòng/IT (5/8 câu). Theo nhóm, DistilBERT bắt hết công thức nấu ăn nhưng **để lọt toàn bộ nhóm mã nguồn/log** (baseline bắt 50%), và hai model này chỉ bắt 20% nhóm chăm sóc khách hàng. Mỗi nhóm chỉ 5–11 câu nên tỉ lệ theo nhóm dao động lớn; xem như dấu hiệu chứ không phải số đo chính xác. Số liệu: `reports/figures_summary.json`.

Các số trên chỉ tính điểm của model. Khi phục vụ, API dùng thêm từ điển tin tức (42.254 từ của tập train, `src/docclass/resources/news_vocab.txt`): văn bản có hơn 75% từ lạ bị chuyển người duyệt. Luật này chặn chuỗi gõ bừa mà Transformer không nhận ra; trên cùng bộ 58 câu, RoBERTa tăng từ 50 lên 51 câu, DistilBERT từ 31 lên 34, và không loại thêm bài nào trong 7.600 bài test.

## 6. Thiết lập chi tiết

### Dữ liệu

| Hạng mục | Giá trị |
|---|---|
| Nguồn | AG News (CSV `mhjabreel/CharCnn_Keras`), 4 lớp cân bằng: World, Sports, Business, Sci/Tech |
| Bản thô | 120.000 train · 7.600 test |
| Làm sạch (chỉ phía train) | Bỏ 105 bài mâu thuẫn nhãn, 263 bài trùng, 32 bài trùng với test (leakage) |
| Chia | **107.640 train** · **11.960 validation** (10% train, phân tầng, seed 42) · **7.600 test chuẩn** (giữ nguyên, `preserve_test: true`) |
| Độ dài (token ước tính) | trung vị 48 · p95 68 · p99 91 · dài nhất 230. Chỉ 0,18% số bài dài hơn 128 token |

### Mô hình và siêu tham số

| | Baseline | DistilBERT (challenger) | RoBERTa (champion) |
|---|---|---|---|
| Biểu diễn | TF-IDF 1–2 gram, `max_features` 300.000, `min_df` 2, `sublinear_tf` | `distilbert-base-uncased` (6 lớp, hidden 768), fine-tune toàn bộ | `roberta-base` (12 lớp, hidden 768), fine-tune toàn bộ |
| Bộ phân loại | Logistic Regression, `C` = 8 | Lớp phân loại 768 → 4 | Lớp phân loại 768 → 4 |
| Huấn luyện | – | 2 epoch, batch 32, AdamW lr 5e-5, weight decay 0,01, warmup 10%, fp16 | 2 epoch, batch 32, AdamW lr 2e-5, weight decay 0,01, warmup 10%, fp16 |
| Độ dài đầu vào | – | `max_length` 256, cắt head + tail (75% / 25%) | như DistilBERT |
| Hậu xử lý | – | Temperature Scaling trên validation | Temperature Scaling trên validation |
| Phát hiện ngoài miền | Độ tự tin, tỉ lệ từ lạ | Độ tự tin, tỉ lệ từ lạ (khi phục vụ) | Khoảng cách Mahalanobis tới 4 chủ đề, tỉ lệ từ lạ (khi phục vụ) |
| Seed | 42 | 42 | 42 |

### Môi trường

Google Colab, GPU **Tesla T4**, `torch 2.14.1+cu130`, thư viện theo `requirements.txt`. Baseline train và đo trên CPU của máy Colab.

Đo lại latency trên CPU (stage `select`, `rebenchmark_on_select: true`): MacBook Pro (Mac15,7), chip **Apple M3 Pro**, 12 nhân CPU (6 hiệu năng + 6 tiết kiệm điện), **36 GB RAM**, macOS 27.3, Python 3.13.16, `torch 2.16.0` (bản PyPI, 6 luồng intra-op). Ép CPU bằng biến môi trường `INFERENCE_DEVICE=cpu` (đọc trong `model_io.load_model`) để không dùng MPS.

### Metric

- **Chọn mô hình:** macro-F1 trên toàn bộ validation (11.960 bài).
- **Báo cáo trên test:** accuracy, macro-F1, F1 từng lớp.
- **Calibration:** ECE (15 bin).
- **Từ chối / OOD:** OOD AUROC, FPR@95 (tỷ lệ văn bản OOD lọt qua khi giữ 95% văn bản trong miền), coverage và selective accuracy ở ngưỡng OOD đã chọn. Bộ OOD gồm 8 nhóm văn bản ngoài miền trong `src/docclass/resources/ood_samples.txt`.
- **Vận hành:** latency p50 / p95 cho 1 văn bản (`batch_size=1`, có warm-up), throughput, kích thước mô hình.

## 7. Kết quả chi tiết DistilBERT và baseline (Colab T4, 20/12/2026)

> Mục 7 và 8 ghi lại giai đoạn 20–21/12, khi DistilBERT còn là champion. RoBERTa thay thế từ ngày 23/12; số hiện tại của cả ba model ở mục 3 và [`reports/model_comparison.md`](../reports/model_comparison.md).

| Model | Val macro-F1 | Test accuracy | Test macro-F1 | ECE | Temperature | OOD AUROC | FPR@95 | Coverage | Selective acc. | p50 / p95 (ms) | Throughput (bài/s) | Train (s) | Kích thước (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0,9215 | 0,9196 | 0,9194 | 0,0141 | 1,00 | **0,952** | **0,328** | 0,950 | 0,940 | **1,0 / 1,2** (CPU Colab) | **6.114** | **76** | **21,9** |
| **DistilBERT** | **0,9443** | **0,9428** | **0,9428** | **0,0069** | 1,26 | 0,883 | 0,466 | 0,954 | **0,962** | 7,9 / 10,1 (GPU T4) | 177 | 644 | 268,6 |

Ở thời điểm đó champion là **DistilBERT**, kể cả sau khi đo lại latency trên CPU (xem bên dưới). Cả hai mô hình train trên cùng 107.640 bài (`data_symmetry`: đối xứng).

### Latency trên CPU (đo lại khi chọn champion)

Cột latency và throughput ở bảng trên lấy từ lúc train trên Colab. API chạy trên CPU (`Dockerfile`), nên stage `select` được chạy lại trên CPU với `rebenchmark_on_select: true` (256 bài test, `batch_size=1`, 3 lần warm-up, 30 lần đo; throughput đo theo lô 64 bài). Máy đo ghi ở mục 6. Chạy 2 lần liên tiếp:

| Model | Thiết bị | Lần 1: p50 / p95 (ms) | Lần 2: p50 / p95 (ms) | Throughput (bài/s) | Ngân sách p95 |
|---|---|---|---|---|---|
| TF-IDF + LogReg | CPU M3 Pro | 0,24 / 0,33 | 0,24 / 0,34 | 18.990 / 18.950 | 300 ms |
| DistilBERT | CPU M3 Pro | 11,1 / 21,3 | 10,9 / 20,6 | 68,8 / 69,5 | 300 ms |
| DistilBERT (tham khảo) | GPU T4 | 7,9 / 10,1 | – | 177 | 50 ms (CUDA) |

Hai lần đo chênh nhau dưới 4%. DistilBERT trên CPU chậm khoảng 2 lần so với GPU T4 nhưng vẫn thấp hơn nhiều so với ngân sách 300 ms, nên lúc đó giữ vai trò champion. Lần chọn champion ngày 23/12 đo lại cả ba model: baseline 0,3 ms, DistilBERT 19,9 ms, RoBERTa 39,0 ms (`reports/model_comparison.md`). p95 gần gấp đôi p50, có thể do macOS đưa một số lần chạy sang nhân tiết kiệm điện. Máy chủ x86 phổ thông chạy Docker sẽ chậm hơn M3 Pro, nên khi triển khai cần đo lại trên máy đích.

Với 7.600 bài test, khoảng tin cậy 95% của accuracy vào khoảng **±0,5 điểm**. DistilBERT cao hơn baseline **2,3 điểm**, vượt mức nhiễu này. Kiểm định cặp giữa RoBERTa và DistilBERT ở mục 12.

### F1 từng lớp của DistilBERT (test)

| Lớp | Precision | Recall | F1 | Tỷ lệ `unknown` |
|---|---|---|---|---|
| World | 0,9589 | 0,9447 | 0,9517 | 3,5% |
| Sports | 0,9843 | 0,9874 | **0,9858** | 1,2% |
| Business | 0,9175 | 0,9126 | **0,9150** | 6,6% |
| Sci/Tech | 0,9110 | 0,9263 | 0,9186 | 7,2% |

Chênh lệch recall lớn nhất giữa các lớp là 0,0747. Business và Sci/Tech là hai lớp yếu nhất và bị đẩy sang `unknown` nhiều nhất. Điều này khớp với việc hai chủ đề chồng lấn nhau (tin về công ty công nghệ, cổ phiếu công nghệ). `reports/fairness.md` giờ là báo cáo của RoBERTa: chênh recall 0,0695, F1 thấp nhất 0,922 (Business).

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

## 8. So sánh hai phiên bản code (ablation)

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

## 9. Tính tái lập

Chạy lại phiên bản 1 trên Colab T4 ngày 20/12 (cùng code, cùng seed 42, cùng thư viện) cho **cùng kết quả đến 4 chữ số thập phân** với lần chạy 08/12 ở mọi chỉ số chất lượng (val macro-F1 0,9494, test accuracy 0,9445, OOD AUROC 0,894). Chỉ latency thay đổi (6,8 → 5,7 ms) vì phụ thuộc tải máy. Các nguồn ngẫu nhiên được cố định: chia dữ liệu (`random_state=42`), khởi tạo mô hình (`torch.manual_seed`), thứ tự batch (`np.random.default_rng`), mẫu đo OOD.

## 10. Giới hạn và việc còn lại

- Mỗi cấu hình chạy một lần với một seed; chưa có khoảng tin cậy. Chênh lệch dưới khoảng 0,002 điểm F1 nên xem là bằng nhau.
- DistilBERT và RoBERTa chưa dò siêu tham số (learning rate, số epoch, độ dài) vì mỗi lần fine-tune đầy đủ cần GPU.
- Biểu đồ dự đoán lại (confusion matrix, reliability, coverage, OOD) cần model trong `models/` (kết quả Colab, quản lý bằng DVC). Bản hiện tại vẽ ngày 23/12/2026 với cả ba model.

| Vấn đề | Trạng thái |
|---|---|
| Latency DistilBERT mới đo trên GPU, trong khi API chạy CPU (`Dockerfile`) | **Đã xong** (20/12/2026): p95 CPU 21,3 và 20,6 ms trên Apple M3 Pro, dưới ngân sách 300 ms. RoBERTa đo ngày 23/12: 39,0 ms |
| DistilBERT phát hiện OOD kém hơn baseline (FPR@95 0,47 so với 0,33). Luật chọn champion chưa xét OOD | Champion RoBERTa đã khắc phục (FPR@95 0,12). Luật chọn vẫn chỉ xét F1 và độ trễ; OOD được chặn ở `tests/test_model_validation.py` (bắt ít nhất 50%) |
| Không nạp được DistilBERT từ registry trên máy không có CUDA: `python_model.pkl` (268 MB) chứa cả mô hình với tensor trên CUDA, nên `mlflow.pyfunc.load_model("models:/agnews-classifier@champion")` lỗi khi unpickle. API mặc định đọc `models/champion.json` nên không bị ảnh hưởng; `MLFLOW_MODEL_URI` thì có | Cần sửa `DistilBertPyfunc` để không pickle `clf`, rồi log lại model (không cần train lại) |
| `tests/test_api.py::test_predict_out_of_domain` fail khi champion là DistilBERT (trước 23/12): chuỗi vô nghĩa được đoán `Sci/Tech` với độ tự tin 0,97. DistilBERT không có kiểm tra tỷ lệ OOV theo từ vựng như TF-IDF. Pass khi `MODEL_NAME=baseline` | Champion RoBERTa dùng Mahalanobis nên không còn dựa vào độ tự tin. Vẫn còn nếu ép `MODEL_NAME=distilbert` |
| Bộ OOD chỉ khoảng 60 câu, nên AUROC dao động lớn | Nên mở rộng bằng dữ liệu thật (ví dụ các nhóm 20 Newsgroups không trùng chủ đề AG News) |
| Chưa có kiểm định cặp giữa hai mô hình | **Đã xong** (24/12/2026) cho RoBERTa và DistilBERT: McNemar p = 0,005, xem mục 12. Vẫn thiếu nhiều seed |
| So sánh RoBERTa trong cùng pipeline | **Đã xong** (23/12/2026): RoBERTa lưu ở `models/roberta`, là champion. BERT-base chỉ so trong notebook 8 model (0,941) |
| Chưa có phân tích lỗi thủ công trên các bài DistilBERT đoán sai | Cần làm |
| Biểu đồ còn thiếu: đường ROC cho OOD, và các biểu đồ của DistilBERT | **Đã xong** (21/12/2026): thêm `ood.png` (ROC + theo nhóm) và đường DistilBERT ở mục 4–5 |

## 11. Cách tái hiện và chọn champion

```bash
# RoBERTa đã train sẵn (Colab T4, 22/12): hiệu chỉnh, học ngưỡng ngoài miền, chấm lại
python -m docclass.train_roberta --pretrained <thư mục model>
# Trên Colab T4: mở notebooks/train_distilbert_colab.ipynb, Runtime → Run all
# Trên máy local, sau khi giải nén agnews_results.zip vào repo:
INFERENCE_DEVICE=cpu python -m docclass.champion   # với rebenchmark_on_select: true; ép CPU để không dùng MPS/CUDA
INFERENCE_DEVICE=cpu python -m docclass.fairness
dvc commit train_baseline train_distilbert train_roberta select fairness
```

## 12. RoBERTa và DistilBERT: kiểm định và giới hạn của so sánh

Tái lập: `python -m docclass.significance` (khoảng 1 phút, không cần model hay GPU), kết quả ở [`reports/significance.md`](../reports/significance.md).

**Nguồn số liệu.** Xác suất trên 7.600 bài test của cả hai model lấy từ notebook so sánh 8 model (Colab T4, 22/12/2026), lưu ở `reports/predictions/`. RoBERTa đúng là model đang phục vụ (cùng macro-F1 0,9492). DistilBERT ở đây là **lần train lại ngày 22/12** (0,9436), không phải bản challenger ngày 20/12 (0,9428), vì bản đó không lưu dự đoán từng bài.

### Chênh lệch F1 có phải do ngẫu nhiên?

| | DistilBERT đúng | DistilBERT sai |
|---|---|---|
| **RoBERTa đúng** | 7.078 | 136 |
| **RoBERTa sai** | 93 | 293 |

McNemar: **p = 0,0054**. Hiệu macro-F1 là 0,0057, khoảng 95% từ 0,0018 đến 0,0097. RoBERTa hơn thật nhưng mức hơn nhỏ. Kiểm định này chỉ tính sai số do lấy mẫu bài test, **chưa tính dao động giữa các seed**: mỗi cấu hình mới chạy một seed (hai lần train DistilBERT lệch nhau 0,0008).

### Vì sao phần tự quyết của DistilBERT lại đúng hơn?

| Ngưỡng đang phục vụ | Cách chấm | Coverage | Đúng trên phần tự quyết | Tự quyết đúng / 7.600 | Tự quyết sai |
|---|---|---|---|---|---|
| RoBERTa | Mahalanobis | 95,0% | 95,9% | 6.926 | 293 |
| DistilBERT | Độ tự tin | 95,4% | 96,2% | 6.977 | 274 |

Coverage không giải thích được chênh lệch này: DistilBERT nhỉnh hơn ở cả hai cột. Nguyên nhân là cách chấm. Độ tự tin loại những tin nằm giữa hai chủ đề, tức là đúng những tin dễ sai; Mahalanobis loại những bài xa mọi chủ đề, mà tin lưỡng lự thì không xa. Khi chấm cả hai bằng độ tự tin:

| Coverage | RoBERTa | DistilBERT |
|---|---|---|
| 80% | 98,57% | 98,52% |
| 90% | 97,70% | 97,32% |
| 95% | 96,58% | 96,34% |
| 100% | 94,92% | 94,36% |

RoBERTa bằng hoặc hơn ở mọi mức. Hướng cải thiện: chuyển người duyệt khi bài xa mọi chủ đề **hoặc** độ tự tin thấp. Cách này chưa cài và chưa đo; coverage sẽ giảm.

### OOD chấm cùng một cách

Tỉ lệ văn bản ngoài miền bắt được khi giữ khoảng 95% tin thật ([`reports/ood_methods.csv`](../reports/ood_methods.csv), cùng notebook):

| Cách chấm | RoBERTa, 58 câu | DistilBERT, 58 câu | RoBERTa, 4 nguồn ngoài | DistilBERT, 4 nguồn ngoài |
|---|---|---|---|---|
| Độ tự tin | 48,3% | **53,4%** | 28,8% | **37,7%** |
| Mahalanobis | **87,9%** | 75,9% | **86,3%** | 66,6% |

4 nguồn ngoài là câu hỏi trợ lý ảo, ngân hàng, đánh giá quán ăn và đề lập trình, mỗi nguồn 300 câu, dùng để chọn cách chấm. Phần lớn lợi thế OOD của RoBERTa trong bảng chính đến từ Mahalanobis, không phải từ kiến trúc: nếu chỉ dùng độ tự tin, RoBERTa còn kém DistilBERT. Dùng cùng Mahalanobis thì RoBERTa vẫn hơn. Bộ 58 câu nhỏ, mỗi câu đổi kết quả 1,7 điểm. Chưa đo TF-IDF với Mahalanobis.

### Thời gian train và độ trễ

| | RoBERTa | DistilBERT | Nguồn |
|---|---|---|---|
| Train, Colab T4, 2 epoch | 1.359 s | 699 s (22/12), 644 s (20/12) | `result.json` của notebook, `metrics_distilbert.json` |
| p50 / p95, CPU Apple M3 Pro | 21,4 / 39,0 ms | 10,6 / 19,9 ms | `reports/model_comparison.md` |
| p50 / p95, CPU của Colab | 181 / **290 ms** | 91 / 146 ms | `result.json` của notebook |

Trên CPU Colab, RoBERTa chỉ vừa lọt ngân sách chọn champion (300 ms) và **vượt mục tiêu 250 ms** (NFR-01, cảnh báo `HighLatencyP95`). Số 39 ms chỉ đúng cho máy demo. Mọi số trên là một request mỗi lần: chưa có load test đồng thời, và chưa đo độ trễ GPU của hai model trên cùng một máy.

### Ví dụ hai model bất đồng

| Bài test | Nhãn thật | RoBERTa | DistilBERT |
|---|---|---|---|
| #4751 *Dow Chemical reports 86 percent increase in profit…* | Business | Business (99%) | World (76%) |
| #7326 *EA Signs Five-Year Exclusive NFL Deal…* | Sports | Sports (91%) | Sci/Tech (87%) |
| #6145 *World's oldest man dies aged 113…* | World | World (99%) | Sports (93%) |
| #2516 *Barrichello Wins Chinese Grand Prix…* (ngược lại) | Sports | World (95%) | Sports (98%) |

Trong 136 bài chỉ RoBERTa đúng, một nửa (68 bài) thuộc cặp Business và Sci/Tech. Ví dụ được chọn cho dễ hiểu, không đại diện cho tỉ lệ; confusion matrix của cả ba model ở `reports/figures/`.

### Rò rỉ dữ liệu: khớp chính xác, chưa lọc gần trùng

`prepare` bỏ bài train trùng test sau khi đưa về chữ thường và bỏ dấu câu; feedback trùng test cũng so theo cách đó. Đây là **khớp chính xác**, nên không bắt được cùng một tin do hai hãng đăng, chỉ khác vài từ. Đo bằng cosine TF-IDF, **1.003 bài test (13,2%) có bài train giống từ 0,8 trở lên**. Khi bỏ chúng, F1 không giảm (RoBERTa 0,9506, DistilBERT 0,9449) và khác biệt vẫn có ý nghĩa (p = 0,010), nên kết luận không đổi. Con số "leakage = 0" chỉ nên hiểu là không có bản trùng chính xác.

### Những điểm chưa kiểm chứng

- **Calibration khi có drift:** ECE 0,007 chỉ đo trên test cùng phân phối. Temperature học trên validation cùng nguồn, nên không có gì bảo đảm ECE giữ được khi dữ liệu đổi. Cần một tập tin tức khác nguồn hoặc khác thời kỳ có nhãn.
- **Concept drift:** hệ thống dùng PSI (độ dài, nhãn dự đoán, độ tự tin) và Jensen-Shannon (từ vựng), không dùng embedding hay KS-test. Các độ đo này thấy đầu vào hoặc đầu ra đổi, **không thấy được** trường hợp cùng một bài nhưng nhãn đúng đã khác. Tín hiệu duy nhất cho việc đó là tỉ lệ sửa nhãn (`HighCorrectionRate`), tức là cần người duyệt.
- **Đầu độc feedback:** đồng thuận 0,67 chỉ áp dụng khi cùng một văn bản có từ hai nhãn trở lên; một nhãn đơn lẻ luôn qua. Vì vậy feedback mặc định chờ duyệt, phải có người duyệt ở `/review` (trang này không có đăng nhập); sau đó còn cổng promote trên test cố định.
- **Tỉ lệ replay** (4.000 bài cũ, feedback mới nặng gấp 3 và tối đa 35%) là giá trị chọn theo kinh nghiệm, chưa có thí nghiệm so sánh các tỉ lệ.
- **Đóng gói:** bản model trong MLflow đã chứa trọng số, tokenizer, temperature và tham số Mahalanobis. Ngưỡng OOD nằm ngoài gói đó: ở tag của version khi stage `select` đăng ký, và ở `model_meta/metadata.json` của run. Rollback phải lấy cả hai.
- **Train** transformer đầy đủ vẫn chạy tay trên Colab; retrain từ feedback thì tự động.
