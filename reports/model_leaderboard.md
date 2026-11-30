# 5G Power Consumption Forecasting — Unified Model Leaderboard

| Model                         | Split       |    MAE |   RMSE |   sMAPE (%) |     R2 | Notes                                           |
|:------------------------------|:------------|-------:|-------:|------------:|-------:|:------------------------------------------------|
| Ablation_No_CNN               | test_seen   | 0.6133 | 0.8332 |      9.8979 | 0.9525 | DL 24h sequence | train=2013.5s | infer=3.934s  |
| Ablation_No_Attention         | test_seen   | 0.6447 | 0.8539 |     10.7391 | 0.9501 | DL 24h sequence | train=655.0s | infer=4.467s   |
| Hybrid_CNN_GRU_Attn_StaticEmb | test_seen   | 0.6527 | 0.898  |     10.4918 | 0.9448 | DL 24h sequence | train=902.8s | infer=1.847s   |
| Ablation_No_Embedding         | test_seen   | 0.7181 | 0.9724 |     11.9544 | 0.9353 | DL 24h sequence | train=1249.2s | infer=1.838s  |
| Ablation_No_CNN               | test_unseen | 0.5464 | 0.7879 |      6.8624 | 0.9612 | DL 24h sequence | train=2013.5s | infer=12.151s |
| Hybrid_CNN_GRU_Attn_StaticEmb | test_unseen | 0.5549 | 0.7994 |      6.9002 | 0.9601 | DL 24h sequence | train=902.8s | infer=5.298s   |
| Ablation_No_Embedding         | test_unseen | 0.5702 | 0.825  |      7.1022 | 0.9575 | DL 24h sequence | train=1249.2s | infer=4.893s  |
| Ablation_No_Attention         | test_unseen | 0.5905 | 0.8314 |      7.4265 | 0.9568 | DL 24h sequence | train=655.0s | infer=10.751s  |
| Ablation_No_CNN               | val         | 0.5896 | 0.7915 |      9.5698 | 0.9567 | DL 24h sequence | train=2013.5s | infer=4.081s  |
| Ablation_No_Attention         | val         | 0.6201 | 0.8169 |     10.3732 | 0.9538 | DL 24h sequence | train=655.0s | infer=3.779s   |
| Hybrid_CNN_GRU_Attn_StaticEmb | val         | 0.6322 | 0.8596 |     10.2494 | 0.9489 | DL 24h sequence | train=902.8s | infer=1.899s   |
| Ablation_No_Embedding         | val         | 0.6892 | 0.9202 |     11.585  | 0.9414 | DL 24h sequence | train=1249.2s | infer=2.021s  |
