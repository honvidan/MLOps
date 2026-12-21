# Thực nghiệm và đánh giá

Tài liệu này tổng hợp các thí nghiệm của nhóm và đọc kết quả. Số liệu gốc nằm trong `reports/`, biểu đồ trong `reports/figures/`, mọi run baseline được log vào MLflow (experiment `agnews-classification-experiments`).

**Giao thức chung.** Mọi run học trên cùng tập train đã làm sạch (107.640 bài, hoặc tập con phân tầng với seed 42), chọn cấu hình theo **macro-F1 trên tập validation** (11.960 bài), sau đó mới báo cáo trên tập test chuẩn 7.600 bài. Tập test không dùng để chọn bất cứ thứ gì.

**Tái lập:**

```bash
export PYTHONPATH=src:.
python -m docclass.experiments    # 9 cấu hình + learning curve, khoảng 10 phút trên CPU 4 nhân
python -m docclass.figures        # vẽ lại toàn bộ biểu đồ; giải nén kết quả Colab vào models/ để có cả DistilBERT
```

## 1. Chọn cấu hình baseline (9 run)

Biến thay đổi: độ dài n-gram (1, 1–2, 1–3), số đặc trưng tối đa (100k, 300k, 500k) và hệ số điều chuẩn C của Logistic Regression (1, 4, 8, 16). Bảng đầy đủ: [`reports/experiments.md`](../reports/experiments.md).

![Chọn cấu hình baseline](../reports/figures/experiments_config.png)

**Đọc kết quả:**
- **Thêm bigram có ích nhất**: từ 1-gram lên 1–2-gram tăng khoảng 0,3–0,7 điểm val macro-F1 ở cùng C. Lên 1–3-gram với 500k đặc trưng gần như không thêm gì (0,9218 so với 0,9215) mà train lâu gần gấp đôi (82 s so với 44 s).
- **C nhỏ (C = 1) điều chuẩn quá mạnh**: F1 vẫn ổn nhưng xác suất bị nén, ECE lên 0,069 (gấp 5 lần C = 8). C từ 4 đến 16 cho F1 gần như bằng nhau.
- **Cao nhất theo val là 1–2-gram 300k C = 4** (0,9221), hơn cấu hình đang dùng C = 8 (0,9215) đúng 0,0006 điểm. Mức chênh này nhỏ hơn nhiều so với dao động giữa các cấu hình lân cận. Ngược lại, C = 8 có **ECE chỉ bằng một nửa** (0,014 so với 0,028). Hệ thống dùng độ tin cậy để quyết định tin nào tự định tuyến, tin nào chuyển người duyệt (ngưỡng OOD), nên nhóm giữ **C = 8** trong `params.yaml`: đổi 0,0006 điểm F1 lấy xác suất đáng tin gấp đôi.
- Cấu hình C = 8 chạy lại trong thí nghiệm này cho đúng số của lần chạy trên Colab (val 0,9215, test 0,9194, ECE 0,0141), tức là pipeline tái lập được.

## 2. Learning curve: dữ liệu và loại model

Baseline với cấu hình đang dùng, train trên 2.000 đến 107.640 bài. Hai điểm DistilBERT lấy từ hai lần chạy thật, ghi nguồn trong [`reports/reported_runs.json`](../reports/reported_runs.json): CPU 8.000 bài 1 epoch (GitHub Actions `retrain.yml`, run 50724674180) và Colab T4 đủ dữ liệu 2 epoch.

![Learning curve](../reports/figures/learning_curve.png)

| Train | TF-IDF + LogReg | DistilBERT |
|---|---|---|
| 2.000 bài | 0,846 | – |
| 8.000 bài | 0,886 | **0,910** (CPU, 1 epoch, 12 phút train) |
| 20.000 bài | 0,898 | – |
| 50.000 bài | 0,910 | – |
| 107.640 bài | 0,919 | **0,943** (Colab T4, 2 epoch, 11 phút train) |

**Đọc kết quả:**
- Baseline vẫn tăng đều khi thêm dữ liệu nhưng chậm dần: từ 50k lên 108k chỉ thêm 0,9 điểm.
- **DistilBERT chỉ với 8.000 bài (0,910) đã ngang baseline dùng 50.000 bài (0,910)**. Lợi thế của transfer learning rõ nhất khi ít dữ liệu có nhãn, đúng với tình huống feedback mới về ít.
- Hai điểm DistilBERT khác cả số epoch lẫn phần cứng nên không nối thành đường; chúng chỉ cho thấy mức chất lượng ở hai đầu.
- Hệ quả cho vận hành: retrain theo lịch trên CPU vẫn có thể dùng DistilBERT với tập nhỏ (0,910 > baseline 0,886 ở cùng 8.000 bài), nhưng lần chạy đó **bị gate chặn** vì chỉ bắt được 43% văn bản ngoài miền (ngưỡng 50%). Vì vậy champion vẫn là bản fine-tune đầy đủ trên GPU.

## 3. So sánh hai model trên cùng dữ liệu

![So sánh model](../reports/figures/model_comparison.png)

- DistilBERT hơn 2,4 điểm macro-F1 và hiệu chỉnh tốt hơn (ECE 0,007 so với 0,014).
- Baseline phát hiện văn bản ngoài miền tốt hơn (OOD AUROC 0,952 so với 0,883): từ lạ không có trong từ điển TF-IDF làm độ tin cậy tụt rõ, còn DistilBERT vẫn tự tin với văn bản lạ. Đây là lý do baseline được giữ làm challenger và là hạn chế đã ghi ở slide.

## 4. Baseline nhầm ở đâu

![Confusion matrix baseline](../reports/figures/confusion_matrix_baseline.png)

- **Business và Sci/Tech nhầm lẫn nhiều nhất**: 7,4% tin Business bị đoán là Sci/Tech và 6,2% ngược lại. Đây là tin về công ty công nghệ (IPO của Google, kết quả kinh doanh của Amazon), nằm giữa hai chủ đề. Ví dụ phân tích từng bước ở bài test #3800 cho thấy baseline còn bị kéo về Business bởi mẫu mã cổ phiếu của Reuters "(GOOG.O: Quote, Profile, Research)".
- **Sports gần như không nhầm** (97,8% đúng): từ vựng thể thao rất riêng.
- World bị rải đều sang ba lớp còn lại (2,6–3,7%), vì tin thế giới hay chứa yếu tố kinh tế hoặc khoa học.

## 5. Độ tin cậy và tỉ lệ tự động

![Reliability diagram](../reports/figures/reliability.png)

Đường gần với đường chéo nghĩa là "model nói 80% thì đúng khoảng 80%". Baseline hơi **thiếu tự tin** ở vùng 0,5–0,8 (đúng nhiều hơn mức nó báo), nhưng ECE tổng chỉ 0,014.

![Coverage curve](../reports/figures/coverage.png)

Đường này trả lời câu hỏi vận hành: muốn tự động định tuyến bao nhiêu phần trăm tin và chấp nhận độ chính xác bao nhiêu. Ở ngưỡng OOD đang dùng (chọn trên val để giữ 95% tin), baseline tự định tuyến **95% tin với độ chính xác 94,0%**; 5% còn lại chuyển người duyệt. Muốn chính xác 97% thì chỉ tự động được khoảng 79% tin, muốn 98% thì còn khoảng 64%.

## 6. Giới hạn của các thí nghiệm

- Mỗi cấu hình chạy một lần với một seed; chưa có khoảng tin cậy. Chênh lệch dưới khoảng 0,002 điểm F1 nên xem là bằng nhau.
- DistilBERT chưa dò siêu tham số (learning rate, số epoch, độ dài) vì mỗi lần fine-tune đầy đủ cần GPU.
- Confusion matrix, reliability và coverage của DistilBERT champion cần model trong `models/distilbert/` (kết quả Colab). Giải nén `agnews_results.zip` rồi chạy `python -m docclass.figures` để vẽ thêm đường DistilBERT vào các biểu đồ trên.
