**Hane anomali (zor senaryo): olay F1 (val-dev / val-hold / test) ve test PR-AUC, ROC-AUC**

| Yöntem | val-dev olay F1 | val-hold olay F1 | test olay F1 | test PR-AUC | test ROC-AUC |
|---|---|---|---|---|---|
| A0 | 0,302 | 0,235 | 0,291 | 0,069 | 0,641 |
| A1 | 0,221 | 0,361 | 0,223 | 0,073 | 0,626 |
| A2 | 0,141 | 0,219 | 0,203 | 0,109 | 0,742 |
| A3-ens-norm | 0,299 | 0,504 | 0,306 | 0,127 | 0,729 |
| A3-s2s-hmean | 0,424 | 0,392 | 0,347 | 0,120 | 0,741 |
| A3-s2s-norm | 0,346 | 0,431 | 0,318 | 0,130 | 0,731 |
| A5-mean-z | 0,357 | 0,394 | 0,317 | 0,100 | 0,717 |

Kaynak: results/tables/final_anomaly_val_vs_test.csv. Eşikler ana senaryonun val-dev seçimidir; val 10, test 5 seed ortalaması.
