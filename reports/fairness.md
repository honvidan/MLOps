# Fairness report: distilbert (v1)

Accuracy tổng: **0.9428**

## 1. Theo chủ đề

| Lớp | Precision | Recall | F1 | Support | Tỉ lệ unknown |
|---|---|---|---|---|---|
| World | 0.9589 | 0.9447 | 0.9517 | 1900 | 0.035 |
| Sports | 0.9843 | 0.9874 | 0.9858 | 1900 | 0.012 |
| Business | 0.9175 | 0.9126 | 0.9150 | 1900 | 0.066 |
| Sci/Tech | 0.9110 | 0.9263 | 0.9186 | 1900 | 0.072 |

Chênh lệch recall lớn nhất giữa các lớp: **0.0747**

## 2. Theo nguồn tin

| Nguồn | n | Accuracy | Macro-F1 | Tỉ lệ unknown | Lệch so với tổng |
|---|---|---|---|---|---|
| AFP | 199 | 0.9397 | 0.9230 | 0.065 | -0.0031 |
| AP | 537 | 0.9665 | 0.9176 | 0.022 | +0.0237 |
| Reuters | 783 | 0.9566 | 0.9491 | 0.036 | +0.0138 |
| Unattributed | 5999 | 0.9387 | 0.9386 | 0.049 | -0.0041 |
| Yahoo/Other wire | 82 | 0.9634 | 0.9116 | 0.000 | +0.0207 |

Nguồn lệch quá 5%: không có. Lưu ý: tỉ lệ chủ đề của mỗi nguồn khác nhau (vd. AFP chủ yếu là World), nên một phần chênh lệch đến từ độ khó của chủ đề chứ không hẳn do nguồn.

## 3. Counterfactual

| Thay đổi | Số văn bản | Tỉ lệ đổi nhãn | Thay đổi độ tự tin TB |
|---|---|---|---|
| gender | 500 | 0.0020 | 0.0024 |
| region | 300 | 0.0100 | 0.0163 |
