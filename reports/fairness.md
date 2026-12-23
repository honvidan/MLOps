# Fairness report: roberta (vlocal)

Accuracy tổng: **0.9492**

## 1. Theo chủ đề

| Lớp | Precision | Recall | F1 | Support | Tỉ lệ unknown |
|---|---|---|---|---|---|
| World | 0.9609 | 0.9579 | 0.9594 | 1900 | 0.070 |
| Sports | 0.9863 | 0.9868 | 0.9866 | 1900 | 0.030 |
| Business | 0.9276 | 0.9174 | 0.9225 | 1900 | 0.058 |
| Sci/Tech | 0.9221 | 0.9347 | 0.9284 | 1900 | 0.043 |

Chênh lệch recall lớn nhất giữa các lớp: **0.0695**

## 2. Theo nguồn tin

| Nguồn | n | Accuracy | Macro-F1 | Tỉ lệ unknown | Lệch so với tổng |
|---|---|---|---|---|---|
| AFP | 199 | 0.9497 | 0.9358 | 0.015 | +0.0005 |
| AP | 537 | 0.9721 | 0.9393 | 0.045 | +0.0229 |
| Reuters | 783 | 0.9706 | 0.9662 | 0.017 | +0.0214 |
| Unattributed | 5999 | 0.9440 | 0.9440 | 0.056 | -0.0052 |
| Yahoo/Other wire | 82 | 0.9756 | 0.9466 | 0.037 | +0.0264 |

Nguồn lệch quá 5%: không có. Lưu ý: tỉ lệ chủ đề của mỗi nguồn khác nhau (vd. AFP chủ yếu là World), nên một phần chênh lệch đến từ độ khó của chủ đề chứ không hẳn do nguồn.

## 3. Counterfactual

| Thay đổi | Số văn bản | Tỉ lệ đổi nhãn | Thay đổi độ tự tin TB |
|---|---|---|---|
| gender | 500 | 0.0020 | 0.0019 |
| region | 300 | 0.0100 | 0.0156 |
