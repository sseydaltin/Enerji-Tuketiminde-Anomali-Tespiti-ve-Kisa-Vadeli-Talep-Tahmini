# Rapor görselleri

`python scripts/build_report_assets.py` ile üretildi (300 dpi PNG). Yalnız `results/` ve `data/` okunur; model eğitilmez. Tek istisna G11: kayıtlı checkpoint'lerle çıkarım (aşağıda). Renkler rol bazlıdır: mavi = final model, yeşil = diğer sinir ağı, mor = klasik ML / ağaç, gri kesikli = naif referans; LEAD alt türleri turuncu (boşluk kenarı), gök mavisi (donmuş), vermilyon (davranışsal).

| Görsel | Açıklama | Kaynak | Not |
|---|---|---|---|
| `G01_sistem_akisi.png` | Üç veri setinin ön işleme → bölme → model → çıktı akışı. | README.md §1; docs/sunum/kod_haritasi.md |  |
| `G02_mimari_seq2seq.png` | Seq2Seq-LSTM (F10-opt) kodlayıcı–çözücü mimarisi ve tensör boyutları. | models/F10-opt_best.pt (forecast, state_dict şekilleri); src/models/seq2seq.py |  |
| `G03_mimari_lstm.png` | LSTM (F5-opt) mimarisi ve tensör boyutları. | models/F5-opt_best.pt; src/models/lstm.py |  |
| `G04_mimari_gru.png` | Hane GRU (F6-C) ve LEAD L2 GRU (eksiklik maskeli) mimarileri. | models/F6-C_best.pt; src/pipelines/lead_models.py (sequence_array); src/models/lead_classifiers.py; configs/lead.yaml; results/lead/experiments.csv |  |
| `G05_mimari_lstm_ae.png` | LSTM-Autoencoder (A2) mimarisi ve yeniden yapılandırma skoru. | models/A2_best.pt; configs/config.yaml (anomaly.ae); src/models/autoencoder.py |  |
| `G06_artik_skoru_akisi.png` | Final hane anomali yönteminin (A3-s2s-norm) skor akışı. | results/tables/anomaly_protocol_selection.csv; src/models/residual_detector.py |  |
| `G07_hane_oruntu.png` | Hane tüketiminin günlük ve haftalık örüntüsü (yalnız eğitim dönemi). | data/processed/hourly.parquet; configs/config.yaml (split.train) |  |
| `G08_ornek_seriler.png` | Üç veri setinden birer örnek seri (hane, şebeke, LEAD). | data/processed/hourly.parquet, eld_hourly.parquet, lead_clean.parquet; results/lead/tables/building_summary.csv |  |
| `G09_bolme_zaman_cizelgesi.png` | Hane ve şebeke verisinin kronolojik bölme çizelgesi. | configs/config.yaml (split, val_dev, val_hold); configs/eld.yaml (split) |  |
| `G10_lead_bina_bolmesi.png` | LEAD'in bina bazlı bölmesi (3 seed). | results/lead/tables/splits.csv |  |
| `G11_tahmin_ornegi_hafta.png` | Test döneminden bir haftada gerçek tüketim, F13-ens ve SN168. | models/F10-opt_best.pt, models/F5-opt_best.pt (çıkarım); results/tables/F13-ens_weight_grid_val.csv; data/processed/hourly.parquet | Kayıtlı tahmin dizisi olmadığı için yalnız kayıtlı checkpoint'lerle tahmin üretildi; model eğitilmedi, metrik hesaplanmadı, bu grafikten rapora sayı aktarılmaz (kullanıcı kararı 2026-11-28). Hafta sabit kuralla seçildi (testin ilk tam, doldurulmamış haftası), sonuca göre değil. |
| `G12_tahmin_model_karsilastirma.png` | Bütün tahmin modellerinin val ve test MAE'si. | results/tables/final_forecast_val_vs_test.csv |  |
| `G13_ufka_gore_mae.png` | Hane ve şebekede ufka göre test MAE'si. | results/tables/forecast_test_horizon.csv; results/eld/tables/forecast_test_horizon.csv | 3 seed'li modellerde eğri seed ortalamasıdır. |
| `G14_sentetik_anomali_turleri.png` | Dört sentetik anomali türünün orijinal seri üzerinde örneği. | src/core/inject_anomalies.py; configs/config.yaml (protocol.scenarios.main); data/processed/hourly.parquet | Enjeksiyon kopyada yapılır; orijinal veri değişmez. Grafik yalnız gösterimdir, metrik içermez. |
| `G15_hane_anomali_donemler.png` | Hane anomali yöntemlerinin üç dönemde olay F1'i. | results/tables/final_anomaly_val_vs_test.csv | Hedef çizgisi 0,70 öneri formundaki H3 hedefidir (sonuç değil). |
| `G16_hane_vs_sebeke.png` | Hane ve şebekede aynı yöntemlerin test sonuçları. | results/eld/tables/hane_vs_sebeke_forecast.csv; results/eld/tables/hane_vs_sebeke_anomaly.csv | MAPE* hanede yalnız y > 0,1 kW saatlerde; MAE ölçekler arasında kıyaslanmaz. |
| `G17_lead_alt_tur_ornekleri.png` | LEAD'de üç etiket alt türünden birer örnek olay. | data/processed/lead_clean.parquet; src/datasets/lead/features.py (evaluation_labels) |  |
| `G18_lead_val_test.png` | LEAD'de val'den teste PR-AUC değişimi (davranışsal ve genel). | results/lead/tables/test_summary_val_vs_test.csv | Sapmanın olası nedeni parça bileşimidir (lead_sonuclar.md §6.1); final model testte değiştirilmedi. |
| `G19_lead_alt_tur_prauc.png` | LEAD test PR-AUC'si alt tür bazında, taban değerleriyle. | results/lead/tables/test_summary_val_vs_test.csv |  |
| `G20_lead_roc_pr.png` | LEAD test ROC ve PR eğrileri (seed 42), genel ve davranışsal dilim. | results/lead/scores/test_bina_42_*.npy; data/processed/lead_clean.parquet; src/datasets/lead/splits.py | Yalnız eğri çizildi; eğri altı alanlar rapora results/lead/tables/test_results.csv'den alınır. L5-FE çizilmedi, çünkü seed 42'de GRU ağırlığı 0 ve eğrisi L1-FE ile aynı (lead_val_ozet.md §3). |
| `G21_lead_shap.png` | LEAD'de alt tür bazında en önemli öznitelikler (SHAP, kayıtlı çıktı). | results/lead/tables/fe_shap_slices.csv | Gösterilen model L1-FE'dir (test sonrası gözlem modeli), final model L1 behavior DEĞİLDİR. Final modelin kayıtlı SHAP çıktısı yok; SHAP yeniden hesaplanmadı. |
| `G22_sinir_agi_vs_diger.png` | Her veri setinde en iyi sinir ağı ile en iyi klasik/ağaç model. | results/tables/final_forecast_val_vs_test.csv; results/eld/tables/forecast_test_results.csv; results/lead/tables/test_summary_val_vs_test.csv | Bu grafikteki 'en iyi' testte betimleyicidir, seçim değildir. Hanede sinir ağı ailesine F13-ens (iki sinir ağının topluluğu) dahildir. LEAD panelinde final model L1 behavior her zaman gösterilir; L5-FE hibrit (LightGBM+GRU) olarak ayrı etiketlidir (iki seed'de GRU ağırlığı 0, lead_val_ozet.md §3). Offline L1-OFF ve literatür referansı IF dışarıda. |
| `G23_literatur_kiyas.png` | LEAD genel ROC-AUC: literatür değerleri ve bizim sonuçlar, koşul farklarıyla. | docs/lead_sonuclar.md §5; results/lead/tables/test_summary_val_vs_test.csv; Kaggle 0,9866: Fu, Arjunan & Miller, BuildSys 2022, doi:10.1145/3563357.3566147 (değer bildirinin özetinde: private leaderboard ROC-AUC) | Literatür künyeleri Crossref ile doğrulandı (docs/rapor/kaynakca.md); Buaprakhong vd. 0,952 değeri tam metinde (ensemble AUC-ROC) ve kullanıcı tarafından elle kontrol edildi (2026-11-28). Hane literatür kıyası açık soru 7'ye bağlı olduğu için eklenmedi. |

Tablolar `docs/rapor/tables/` altında (CSV ham değer, MD Türkçe ondalık):

- `T01_veri_setleri`: Veri setlerinin özeti — data/processed/hourly.parquet (hane, betikle sayıldı); results/eld/tables/eld_data_report.csv; results/lead/tables/dataset_summary.csv
- `T02_bolme`: Kronolojik bölme: tarihler ve örnek sayıları — configs/config.yaml, configs/eld.yaml; data/processed/hourly.parquet (saat sayımı); results/tables/eval_consistency_val.csv, forecast_test_results.csv; results/eld/tables/forecast_test_results.csv
- `T03_hiperparametreler`: Sinir ağı modellerinin hiperparametreleri — models/F10-opt_best.pt, F5-opt_best.pt, F6-C_best.pt (forecast metadata); configs/config.yaml (anomaly.ae); results/lead/experiments.csv (L2, full)
- `T04_hane_tahmin_val_test`: Hane tahmini: val ve test (24 saat ufuk, kW) — results/tables/final_forecast_val_vs_test.csv
- `T05_hane_anomali`: Hane anomali: olay F1 (val-dev / val-hold / test) ve test PR-AUC, ROC-AUC — results/tables/final_anomaly_val_vs_test.csv
- `T06_lead_val_test`: LEAD: davranışsal (other) ve genel PR-AUC, val ve test — results/lead/tables/test_summary_val_vs_test.csv
- `T07_lead_alt_turler`: LEAD test PR-AUC'si dilim bazında (taban = pozitif oranı) — results/lead/tables/test_summary_val_vs_test.csv
- `T08_test_sonrasi_gozlemler`: Test sonrası gözlemler (final sonuç değildir) — results/lead/tables/test_summary_val_vs_test.csv; results/tables/a6_val_summary.csv
