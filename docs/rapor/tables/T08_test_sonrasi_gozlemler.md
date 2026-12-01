**Test sonrası gözlemler (final sonuç değildir)**

| Gözlem | Model | other PR-AUC | genel PR-AUC | genel ROC-AUC | olay F1 |
|---|---|---|---|---|---|
| LEAD test | L1 LightGBM, behavior (final) | 0,051 | 0,646 | 0,899 | – |
| LEAD test | L1-FE LightGBM, full | 0,120 | 0,819 | 0,954 | – |
| LEAD test | L5-FE LightGBM+GRU, full | 0,125 | 0,818 | 0,956 | – |
| Hane val-hold (A6, test sonrası) | A3-s2s-norm | – | – | – | 0,494 |
| Hane val-hold (A6, test sonrası) | A5-mean-z | – | – | – | 0,462 |
| Hane val-hold (A6, test sonrası) | A6-dual | – | – | – | 0,565 |
| Hane val-hold (A6, test sonrası) | A6-dual+taban | – | – | – | 0,635 |

Kaynak: results/lead/tables/test_summary_val_vs_test.csv; results/tables/a6_val_summary.csv. A6-dual+taban'daki taban kuralı ders dışından bir öğretim üyesinin önerisidir (v2). A6 varyantları test kümesinde çalıştırılmadı.
