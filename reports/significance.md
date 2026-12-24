# Kiểm định cặp: roberta và distilbert

Sinh bởi `python -m docclass.significance` từ xác suất lưu ở `reports/predictions/`.

## McNemar trên 7600 bài test

| | distilbert đúng | distilbert sai |
|---|---|---|
| **roberta đúng** | 7078 | 136 |
| **roberta sai** | 93 | 293 |

p = 0,0054 (nhị thức chính xác, hai phía). Hiệu macro-F1 = 0,0057, khoảng 95% (bootstrap cặp): 0,0018 đến 0,0097.

## Độ chính xác ở cùng tỉ lệ tự động (cùng chấm bằng xác suất cực đại)

| Coverage | roberta | distilbert |
|---|---|---|
| 80% | 0,9857 | 0,9852 |
| 90% | 0,9770 | 0,9732 |
| 95% | 0,9658 | 0,9634 |
| 100% | 0,9492 | 0,9436 |

## Bài test gần trùng bài train (cosine TF-IDF 1-2 gram)

| Ngưỡng | Số bài gần trùng | Tỉ lệ | F1 roberta khi bỏ chúng | F1 distilbert khi bỏ chúng | p McNemar |
|---|---|---|---|---|---|
| ≥ 0,9 | 602 | 7,9% | 0,9495 | 0,9440 | 0,0105 |
| ≥ 0,8 | 1003 | 13,2% | 0,9506 | 0,9449 | 0,0101 |
| ≥ 0,7 | 1372 | 18,1% | 0,9503 | 0,9445 | 0,0122 |
