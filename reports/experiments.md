# Thí nghiệm baseline (TF-IDF + Logistic Regression)

Sinh bởi `python -m docclass.experiments`. Train 107,640 bài, val 11,960 bài, test 7,600 bài. Chọn theo `val_macro_f1`; test chỉ để báo cáo. Mọi run có trong MLflow, experiment `agnews-classification-experiments`.

## 1. Chọn cấu hình (9 run)

| name | n_features | val_macro_f1 | test_macro_f1 | test_accuracy | test_ece | train_time_s |
|---|---|---|---|---|---|---|
| 1gram C=1 | 42,260 | 0.9172 | 0.9143 | 0.9145 | 0.0528 | 18 |
| 1gram C=4 | 42,260 | 0.9183 | 0.9132 | 0.9133 | 0.0175 | 20 |
| 1gram C=8 | 42,260 | 0.9144 | 0.9128 | 0.9129 | 0.0152 | 24 |
| 1-2gram 100k C=8 | 100,000 | 0.9202 | 0.9187 | 0.9188 | 0.0145 | 37 |
| 1-2gram 300k C=1 | 300,000 | 0.9205 | 0.9133 | 0.9134 | 0.0694 | 36 |
| **1-2gram 300k C=4** | 300,000 | 0.9221 | 0.9213 | 0.9214 | 0.0279 | 51 |
| 1-2gram 300k C=8 | 300,000 | 0.9215 | 0.9194 | 0.9196 | 0.0141 | 44 |
| 1-2gram 300k C=16 | 300,000 | 0.9207 | 0.9196 | 0.9197 | 0.0150 | 47 |
| 1-3gram 500k C=8 | 500,000 | 0.9218 | 0.9202 | 0.9204 | 0.0140 | 82 |

Cấu hình tốt nhất theo val: **1-2gram 300k C=4** (val 0.9221, test 0.9213).

## 2. Learning curve (cấu hình 1-2gram 300k C=8)

| name | n_features | val_macro_f1 | test_macro_f1 | test_accuracy | test_ece | train_time_s |
|---|---|---|---|---|---|---|
| 2,000 bài | 12,532 | 0.8535 | 0.8458 | 0.8466 | 0.1193 | 1 |
| 8,000 bài | 45,257 | 0.8910 | 0.8861 | 0.8864 | 0.0624 | 5 |
| 20,000 bài | 102,267 | 0.9038 | 0.8984 | 0.8987 | 0.0322 | 15 |
| 50,000 bài | 223,967 | 0.9143 | 0.9095 | 0.9096 | 0.0175 | 25 |
| 107,640 bài | 300,000 | 0.9215 | 0.9194 | 0.9196 | 0.0141 | 44 |

