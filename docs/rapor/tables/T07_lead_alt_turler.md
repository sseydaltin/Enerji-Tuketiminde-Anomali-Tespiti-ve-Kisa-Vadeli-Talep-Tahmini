**LEAD test PR-AUC'si dilim bazında (taban = pozitif oranı)**

| Dilim | Taban | L1 LightGBM, behavior (final) | L1-FE LightGBM, full | L2-FE GRU, full | L5-FE LightGBM+GRU, full | L4 Seq2Seq artığı |
|---|---|---|---|---|---|---|
| gap_edge | 0,00304 | 0,252 | 0,623 | 0,379 | 0,606 | 0,175 |
| frozen | 0,015 | 0,813 | 0,958 | 0,908 | 0,953 | 0,085 |
| other | 0,00496 | 0,051 | 0,120 | 0,109 | 0,125 | 0,094 |
| paylaşılan | 0,016 | 0,669 | 0,865 | 0,816 | 0,863 | 0,144 |
| tekil | 0,00667 | 0,474 | 0,591 | 0,489 | 0,580 | 0,065 |
| genel | 0,023 | 0,646 | 0,819 | 0,768 | 0,818 | 0,158 |

Kaynak: results/lead/tables/test_summary_val_vs_test.csv
