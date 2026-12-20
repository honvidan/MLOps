# Data quality report (AG News, pandera)

## train (107640 dòng)

| Check | Kết quả | Chi tiết |
|---|---|---|
| schema | PASS |  |
| labels_in_set | PASS |  |
| text_length_bounds | PASS | chars(p50=228, p99=429, max=973); words(p50=37, p99=70, max=177) |
| no_blank_text | PASS |  |
| min_rows | PASS | 107640 |
| all_classes_present | PASS | ['Business', 'Sci/Tech', 'Sports', 'World'] |
| class_balance | PASS | max/min = 1.00 |
| duplicate_ratio | PASS | 0.0000 |
| no_label_conflict | PASS |  |

## val (11960 dòng)

| Check | Kết quả | Chi tiết |
|---|---|---|
| schema | PASS |  |
| labels_in_set | PASS |  |
| text_length_bounds | PASS | chars(p50=228, p99=433, max=976); words(p50=37, p99=69, max=171) |
| no_blank_text | PASS |  |
| min_rows | PASS | 11960 |
| all_classes_present | PASS | ['Business', 'Sci/Tech', 'Sports', 'World'] |
| class_balance | PASS | max/min = 1.00 |
| duplicate_ratio | PASS | 0.0000 |
| no_label_conflict | PASS |  |

## test (7600 dòng)

| Check | Kết quả | Chi tiết |
|---|---|---|
| schema | PASS |  |
| labels_in_set | PASS |  |
| text_length_bounds | PASS | chars(p50=228, p99=428, max=878); words(p50=37, p99=69, max=137) |
| no_blank_text | PASS |  |
| min_rows | PASS | 7600 |
| all_classes_present | PASS | ['Business', 'Sci/Tech', 'Sports', 'World'] |
| class_balance | PASS | max/min = 1.00 |
| duplicate_ratio | PASS | 0.0000 |
| no_label_conflict | PASS |  |

Trùng lặp train/val: 0.0000% (PASS)

Trùng lặp train/test: 0.0000% (PASS)

## Làm sạch ở bước prepare

| Bước | Số dòng |
|---|---|
| raw_train | 120000 |
| raw_test | 7600 |
| preserve_test | True |
| train_removed_length | 0 |
| train_removed_label_conflict | 105 |
| train_removed_duplicates | 263 |
| test_removed_length | 0 |
| test_removed_label_conflict | 0 |
| test_removed_duplicates | 0 |
| test_internal_duplicates | 1 |
| train_removed_leakage | 32 |
| clean_train | 119600 |
| clean_test | 7600 |
| rows_train | 107640 |
| rows_val | 11960 |
| rows_test | 7600 |
| chars_p50 | 228 |
| chars_p95 | 316 |
| chars_p99 | 429 |
| chars_max | 973 |
| est_tokens_p50 | 48 |
| est_tokens_p95 | 68 |
| est_tokens_p99 | 91 |
| est_tokens_max | 230 |
| pct_over_128_est_tokens | 0.001812 |
| pct_over_256_est_tokens | 0.0 |

## Phân bố nguồn tin (train)

| source           |   count |
|:-----------------|--------:|
| Unattributed     |   85115 |
| Reuters          |   11474 |
| AP               |    7561 |
| AFP              |    2273 |
| Yahoo/Other wire |    1217 |
