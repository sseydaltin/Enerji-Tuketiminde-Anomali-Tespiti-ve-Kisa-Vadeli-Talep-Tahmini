**Sinir ağı modellerinin hiperparametreleri**

| Model | Mimari | Girdi | Ufuk | Gizli × katman | Dropout | lr | Weight decay | Batch | Kayıp | Karıştırma |
|---|---|---|---|---|---|---|---|---|---|---|
| F10-opt | seq2seq | 48 × 9 | 24 | 128 × 1 | 0,355 | 0,00178 | 0,0000566 | 64 | l1 | True |
| F5-opt | lstm | 48 × 9 | 24 | 128 × 2 | 0,341 | 0,000648 | 0,0000518 | 64 | huber | False |
| F6-C | gru | 168 × 15 | 24 | 64 × 2 | 0,200 | 0,00100 | 0,0000100 | 64 | mse | False |
| A2 LSTM-AE | lstm-ae | 24 × 1 | – | 64 → 32 | 0,100 | 0,00100 | 0,000 | 128 | mse | – |
| LEAD L2 (seed 7) | gru-sınıflandırıcı | 48 × C | – | 128 × 1 | 0,180 | 0,00267 | – | 512 | ağırlıklı BCE | – |
| LEAD L2 (seed 42) | gru-sınıflandırıcı | 48 × C | – | 64 × 2 | 0,078 | 0,00138 | – | 512 | ağırlıklı BCE | – |
| LEAD L2 (seed 2026) | gru-sınıflandırıcı | 48 × C | – | 128 × 1 | 0,144 | 0,00292 | – | 512 | ağırlıklı BCE | – |

Kaynak: models/F10-opt_best.pt, F5-opt_best.pt, F6-C_best.pt (forecast metadata); configs/config.yaml (anomaly.ae); results/lead/experiments.csv (L2, full). F10-opt tek katmanlı olduğu için kayıtlı dropout katmanlar arasında uygulanmaz (src/models/seq2seq.py: dropout yalnız layers > 1 iken); etkin değer 0'dır.
