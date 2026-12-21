# So sánh model (champion / challenger)

Luật: cao nhất val_macro_f1 trong các model đủ điều kiện (val_macro_f1 >= 0.8, p95_cpu <= 300ms, p95_cuda <= 50ms).

Kiểm tra đối xứng dữ liệu train: **đối xứng (107640 bài train)**.

| Model | Vai trò | Train rows | Device | val_macro_f1 | test_accuracy | test_macro_f1 | test_ece | temperature | ood_auroc | ood_fpr95 | test_coverage | test_selective_accuracy | latency_p50_ms | latency_p95_ms | throughput_docs_per_s | train_time_s | model_size_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | challenger | 107640 | cpu | 0.9215 | 0.9196 | 0.9194 | 0.0141 | 1.0000 | 0.9522 | 0.3276 | 0.9496 | 0.9404 | 1.0096 | 1.2169 | 6113.7 | 75.6 | 21.9 |
| distilbert | **champion** | 107640 | cuda | 0.9443 | 0.9428 | 0.9428 | 0.0069 | 1.2625 | 0.8829 | 0.4655 | 0.9541 | 0.9622 | 7.9497 | 10.1 | 177.0 | 644.1 | 268.6 |

Điều kiện từng model: baseline: đủ điều kiện (device=cpu, budget<=300ms); distilbert: đủ điều kiện (device=cuda, budget<=50ms)
