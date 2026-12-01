**Hane anomali (ana senaryo): olay F1 (val-dev / val-hold / test) ve test PR-AUC, ROC-AUC**

| Yöntem | val-dev olay F1 | val-hold olay F1 | test olay F1 | test PR-AUC | test ROC-AUC |
|---|---|---|---|---|---|
| A0 | 0,536 | 0,289 | 0,398 | 0,148 | 0,812 |
| A1 | 0,318 | 0,250 | 0,378 | 0,316 | 0,806 |
| A2 | 0,364 | 0,208 | 0,352 | 0,329 | 0,856 |
| A3-ens-norm | 0,617 | 0,559 | 0,401 | 0,245 | 0,862 |
| A3-s2s-hmean | 0,562 | 0,417 | 0,454 | 0,264 | 0,876 |
| A3-s2s-norm | 0,575 | 0,494 | 0,384 | 0,241 | 0,864 |
| A5-mean-z | 0,642 | 0,462 | 0,463 | 0,213 | 0,873 |

Kaynak: results/tables/final_anomaly_val_vs_test.csv. Final yöntem A3-s2s-norm; val 10, test 5 seed ortalaması.
