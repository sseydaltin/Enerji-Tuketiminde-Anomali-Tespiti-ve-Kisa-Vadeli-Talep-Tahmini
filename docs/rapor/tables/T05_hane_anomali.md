**Hane anomali: olay F1 (val-dev / val-hold / test) ve test PR-AUC, ROC-AUC**

| Senaryo | Yöntem | val-dev olay F1 | val-hold olay F1 | test olay F1 | test PR-AUC | test ROC-AUC |
|---|---|---|---|---|---|---|
| zor | A0 | 0,302 | 0,235 | 0,291 | 0,069 | 0,641 |
| zor | A1 | 0,221 | 0,361 | 0,223 | 0,073 | 0,626 |
| zor | A2 | 0,141 | 0,219 | 0,203 | 0,109 | 0,742 |
| zor | A3-ens-norm | 0,299 | 0,504 | 0,306 | 0,127 | 0,729 |
| zor | A3-s2s-hmean | 0,424 | 0,392 | 0,347 | 0,120 | 0,741 |
| zor | A3-s2s-norm | 0,346 | 0,431 | 0,318 | 0,130 | 0,731 |
| zor | A5-mean-z | 0,357 | 0,394 | 0,317 | 0,100 | 0,717 |
| ana | A0 | 0,536 | 0,289 | 0,398 | 0,148 | 0,812 |
| ana | A1 | 0,318 | 0,250 | 0,378 | 0,316 | 0,806 |
| ana | A2 | 0,364 | 0,208 | 0,352 | 0,329 | 0,856 |
| ana | A3-ens-norm | 0,617 | 0,559 | 0,401 | 0,245 | 0,862 |
| ana | A3-s2s-hmean | 0,562 | 0,417 | 0,454 | 0,264 | 0,876 |
| ana | A3-s2s-norm | 0,575 | 0,494 | 0,384 | 0,241 | 0,864 |
| ana | A5-mean-z | 0,642 | 0,462 | 0,463 | 0,213 | 0,873 |

Kaynak: results/tables/final_anomaly_val_vs_test.csv. Final yöntem A3-s2s-norm; val 10, test 5 seed ortalaması.
