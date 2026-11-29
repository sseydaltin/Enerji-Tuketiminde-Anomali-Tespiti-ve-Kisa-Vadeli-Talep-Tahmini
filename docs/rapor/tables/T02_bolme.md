**Kronolojik bölme: tarihler ve örnek sayıları**

| Veri | Küme | Başlangıç | Bitiş | Saat | Doldurulan saat | Değerlendirilen pencere |
|---|---|---|---|---|---|---|
| Hane | Eğitim | 2006-12-16 | 2009-09-30 | 24463 | 138 |  |
| Hane | val-dev | 2009-10-01 | 2009-12-31 | 2208 | 0 | 4213 (val-dev + val-hold) |
| Hane | val-hold | 2010-01-01 | 2010-03-31 | 2160 | 86 |  |
| Hane | Test | 2010-04-01 | 2010-11-26 | 5758 | 208 | 5481 |
| Şebeke | Eğitim | 2012-01-01 | 2013-12-31 | 17544 | 8 |  |
| Şebeke | Doğrulama | 2014-01-01 | 2014-06-30 | 4344 | 2 |  |
| Şebeke | Test | 2014-07-01 | 2014-12-31 | 4416 | 2 | 4368 |

Kaynak: configs/config.yaml, configs/eld.yaml; data/processed/hourly.parquet ve eld_hourly.parquet (saat sayımı); results/tables/eval_consistency_val.csv, forecast_test_results.csv; results/eld/tables/forecast_test_results.csv. Pencere = doldurulmuş hedef içermeyen 24 saatlik hedef penceresi.
