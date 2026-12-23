# So sánh model (champion / challenger)

Luật: cao nhất val_macro_f1 trong các model đủ điều kiện (val_macro_f1 >= 0.8, p95_cpu <= 300ms, p95_cuda <= 50ms).

Kiểm tra đối xứng dữ liệu train: **đối xứng (107640 bài train)**.

| Model | Vai trò | Train rows | Device | val_macro_f1 | test_accuracy | test_macro_f1 | test_ece | temperature | ood_auroc | ood_fpr95 | test_coverage | test_selective_accuracy | latency_p50_ms | latency_p95_ms | throughput_docs_per_s | train_time_s | model_size_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline |  | 107640 | cpu | 0.9215 | 0.9196 | 0.9194 | 0.0141 | 1.0000 | 0.9522 | 0.3276 | 0.9496 | 0.9404 | 0.2353 | 0.3414 | 19476.3 | 75.6 | 21.9 |
| distilbert | challenger | 107640 | cpu | 0.9443 | 0.9428 | 0.9428 | 0.0069 | 1.2625 | 0.8829 | 0.4655 | 0.9541 | 0.9622 | 10.6 | 19.9 | 66.6 | 644.1 | 268.6 |
| roberta (roberta-base) | **champion** | 107640 | cpu | 0.9494 | 0.9492 | 0.9492 | 0.0075 | 1.2363 | 0.9755 | 0.1207 | 0.9499 | 0.9594 | 21.4 | 39.0 | 36.5 | - | 506.8 |

Điều kiện từng model: baseline: đủ điều kiện (device=cpu, budget<=300ms); distilbert: đủ điều kiện (device=cpu, budget<=300ms); roberta: đủ điều kiện (device=cpu, budget<=300ms)
