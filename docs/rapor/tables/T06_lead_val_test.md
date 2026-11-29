**LEAD: davranışsal (other) ve genel PR-AUC, val ve test**

| Model | other PR-AUC val | other PR-AUC test | genel PR-AUC val | genel PR-AUC test | genel ROC-AUC test |
|---|---|---|---|---|---|
| L1 LightGBM, behavior (final) | 0,058 | 0,051 | 0,575 | 0,646 | 0,899 |
| L1-FE LightGBM, full | 0,053 | 0,120 | 0,667 | 0,819 | 0,954 |
| L1-FE LightGBM, behavior | 0,055 | 0,078 | 0,572 | 0,686 | 0,915 |
| L2-FE GRU, full | 0,045 | 0,109 | 0,594 | 0,768 | 0,939 |
| L2-FE GRU, behavior | 0,075 | 0,106 | 0,516 | 0,650 | 0,895 |
| L5-FE LightGBM+GRU, full | 0,053 | 0,125 | 0,668 | 0,818 | 0,956 |
| L5-FE LightGBM+GRU, behavior | 0,074 | 0,108 | 0,583 | 0,692 | 0,923 |
| L4 Seq2Seq artığı | 0,055 | 0,094 | 0,140 | 0,158 | 0,593 |
| L4-semi Seq2Seq artığı | 0,048 | 0,075 | 0,431 | 0,490 | 0,727 |
| L0-A0 z-skoru | 0,057 | 0,035 | 0,361 | 0,383 | 0,735 |
| L0-R3 kural | 0,00734 | 0,00496 | 0,225 | 0,398 | 0,772 |
| Isolation Forest | 0,012 | 0,00839 | 0,089 | 0,200 | 0,762 |
| L1-OFF (offline, yalnız kıyas) | 0,057 | 0,123 | 0,707 | 0,867 | 0,972 |

Kaynak: results/lead/tables/test_summary_val_vs_test.csv. 3 seed ortalaması. L1-OFF offline, yalnız literatür kıyası; seçime girmedi.
