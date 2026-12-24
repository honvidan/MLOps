# Fairness report: baseline (vlocal)

Accuracy tổng: **0.9196**

## 1. Theo chủ đề

| Lớp | Precision | Recall | F1 | Support | Tỉ lệ unknown |
|---|---|---|---|---|---|
| Business | 0.8945 | 0.8884 | 0.8915 | 1900 | 0.064 |
| Sci/Tech | 0.8973 | 0.9058 | 0.9015 | 1900 | 0.065 |
| Sports | 0.9499 | 0.9779 | 0.9637 | 1900 | 0.028 |
| World | 0.9364 | 0.9063 | 0.9211 | 1900 | 0.044 |

Chênh lệch recall lớn nhất giữa các lớp: **0.0895**

## 2. Theo nguồn tin

| Nguồn | n | Accuracy | Macro-F1 | Tỉ lệ unknown | Lệch so với tổng |
|---|---|---|---|---|---|
| AFP | 199 | 0.8844 | 0.8452 | 0.055 | -0.0352 |
| AP | 537 | 0.9255 | 0.8453 | 0.054 | +0.0059 |
| Reuters | 783 | 0.9374 | 0.9240 | 0.020 | +0.0178 |
| Unattributed | 5999 | 0.9175 | 0.9167 | 0.054 | -0.0021 |
| Yahoo/Other wire | 82 | 0.9512 | 0.5966 | 0.024 | +0.0316 |

Nguồn lệch quá 5%: không có. Lưu ý: tỉ lệ chủ đề của mỗi nguồn khác nhau (vd. AFP chủ yếu là World), nên một phần chênh lệch đến từ độ khó của chủ đề chứ không hẳn do nguồn.

## 3. Counterfactual

| Thay đổi | Số văn bản | Tỉ lệ đổi nhãn | Thay đổi độ tự tin TB |
|---|---|---|---|
| gender | 500 | 0.0300 | 0.0217 |
| region | 300 | 0.0244 | 0.0309 |
