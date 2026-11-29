# Final rapor planı (henüz metin yok)

Tarih: 2026-11-28 · Dal: `dilara/rapor` · Durum: **taslak plan, onay bekliyor**

Bu belge final raporun içerik planıdır. Rapor metni, görseller ve tablolar bu plan onaylandıktan sonra üretilecek (`docs/rapor/DILARA_RAPOR_REHBERI.md`, Prompt 2–4). Rapor kuralları `CLAUDE.md` → "Rapor kuralları" bölümündedir.

**Okunan belgeler:** `docs/README.md`, `CLAUDE.md`, `README.md`, `docs/final_sonuclar.md`, `hane_vs_sebeke.md`, `lead_sonuclar.md`, `lead_protokol.md`, `lead_val_ozet.md`, `final_test_protokolu.md`, `gelistirme_protokolu.md`, `deney_gunlugu.md` (tablo kısmı tam; sonraki satırlar konu aramasıyla), `literatur.md`, `literatur_taramasi.md`, `savunma_sorulari.md` (başlıklar), `sunum/kod_haritasi.md`, `docs/rapor/oneri_formu_v1_sunulan.docx`, `docs/oneri_formu/sablon.docx`.

**Plandaki sayılar hakkında:** Bu plan rapor metni değildir. Aşağıda sayı geçen yerler yalnızca "Çelişkiler" bölümündedir ve her birinin kaynak dosyası yanında yazılıdır. Rapora girecek her sayı betikle `docs/rapor/tables/` altına üretilecek.

---

## 0. Kaynak kuralları (docs/README.md'ye göre)

| Kullanılır | Kullanılmaz (kaynak alınmaz) | Yalnız etiketle anılır |
|---|---|---|
| `results/tables/`, `results/eld/tables/`, `results/lead/tables/`; `docs/final_sonuclar.md` §1–§3, `hane_vs_sebeke.md`, `lead_sonuclar.md` §1–§6; protokoller (yöntem ve kurallar için); `tahmin_deneyleri_ozet.md` (val seçim süreci); `deney_gunlugu.md` (karar gerekçesi) | `docs/archive/` tamamı; `dilara/v2-taban-entegrasyon` dalı ve `arsiv/dilara-v2` içeriği (`anomaly_v2_floor_test*`, `v2_entegrasyon_sonuc_ozeti`, `h3_neden_karsilanmadi`); `docs/hocaya_model_sonuclari.md` | "Test sonrası gözlem": `lead_sonuclar.md` §7; `final_sonuclar.md` "Test sonrası geliştirme" (A6). "Geliştirme deneyi": `docs/anomaly_*.md` (6 dosya). v2 / taban kanalı: her anıldığında "ders dışından bir öğretim üyesinin önerisi" |

---

### Kaynak yılı kuralı (hoca isteği, 2026-11-28)
- **Literatür taraması bölümü (3. bölüm) ağırlıklı olarak 2022–2026 kaynaklarına dayanır.**
- 2022 öncesi kaynaklar yalnız iki durumda kullanılır: (a) kullandığımız yöntemin/aracın **orijinal makalesi** (LSTM, GRU, Seq2Seq, Isolation Forest, XGBoost, LightGBM, SHAP, Optuna, Adam vb.); (b) **veri seti künyesi**.
- **Kaynak kullanım notu (kullanıcı, 2026-11-28):** Rubasinghe vd. 2024 (YN04, doi:10.1109/tpwrs.2023.3271325) üç yıl ileri **aylık tepe yük** tahmini yapar (uzun vadeli). Raporda yalnız **Seq2Seq / CNN-LSTM mimari kaynağı** olarak anılır; kısa vadeli tahmin örneği olarak kullanılmaz.
- Yıl, `docs/rapor/kaynakca.md`'deki IEEE künyesinin yılıdır (DOI kaydından). Dağılım ve sınıflandırma: `docs/rapor/kaynak_dogrulama.csv` üzerinden (2026-11-28 dökümü sohbette).

## 1. Bölüm planı

### 1. Özet (TR), Abstract (EN), anahtar kelimeler
- Problem (iki soru), üç veri seti ve rolleri (hane ana veri; ELD aynı yöntemlerle şebeke düzeyi; LEAD gerçek etiketli ek doğrulama).
- Final modeller: F13-ens (tahmin), A3-s2s-norm (hane anomali), L1 behavior (LEAD).
- Ana sonuçlar betikten: hane test MAE ve SN168'e göre kazanç; hane olay F1 ve "H3 F1 hedefi karşılanmadı"; ELD MAPE*/R²/olay F1; LEAD genel ROC-AUC ve `other` PR-AUC (taban ile birlikte).
- Bir cümle protokol: kronolojik / bina bölmesi, test her veri setinde bir kez.
- Abstract, TR özetin birebir çevirisi; anahtar kelimeler 4–5 (TR + EN).
- **Kaynaklar:** `final_forecast_val_vs_test.csv`, `final_anomaly_val_vs_test.csv`, `results/eld/tables/hane_vs_sebeke_*.csv`, `results/lead/tables/test_summary_val_vs_test.csv`.

### 2. Giriş
- Motivasyon: talep–arz dengesi; hane yükünün oynaklığı; anomalinin maliyeti (yalnız doğrulanmış kaynakla).
- İki soru: "Ne kadar tüketilecek?" (24 saatlik tahmin) ve "Ne olağandışı?" (anomali); ikisinin aynı hatta bağlanması (A3: tahmin artığı).
- Araştırma soruları ve hipotezler (form ve README §6.2'den), hedefler H1–H5. Hedeflerin **hedef** olduğu ve sonuç bölümünde tek tek "karşılandı / karşılanmadı" diye işaretleneceği söylenir.
- Kapsam: hane ana; ELD ve LEAD ek deneyler, neden eklendikleri (ELD: toplulaştırma etkisi; LEAD: hanede gerçek etiket yok, hoca önerisi).
- Raporun düzeni (bölüm bölüm bir paragraf).
- **Kaynaklar:** `oneri_formu_v1_sunulan.docx` (§3–§5), README §6.2, `DILARA_RAPOR_REHBERI.md` §0, `lead_protokol.md` §18.1.

### 3. Literatür taraması
- 3.1 Talep tahmini: LSTM/GRU/Seq2Seq temel kaynakları; IHEPC çalışmaları; Gasparin vd. (bize en yakın protokol); ağaç modelleri ve basit doğrusal modellerin güçlülüğü (Zeng vd.).
- 3.2 Zaman serisi anomali tespiti: yeniden yapılandırma (LSTM-AE), tahmin artığı (Hundman vd., Malhotra — doğrulanmalı), Isolation Forest.
- 3.3 Enerji anomali tespiti ve LEAD: Himeur vd. derlemesi; IHEPC'deki 4 anomali çalışması ve sentetik etiket sorunu; LEAD1.0 veri makalesi, Kaggle birincisi (Fu vd.), ASHRAE GEP III kaynakları, Tech Science (künye doğrulanmalı).
- 3.4 Değerlendirme tuzakları: k-katlı CV, naif referans yokluğu, normalize ölçek, MAPE (Hyndman & Koehler), point-adjust (Kim vd.), önemsiz anomali kıyas kümeleri (Wu & Keogh), toplulaştırma (Humeau, Sevlian & Rajagopal, Haben).
- 3.5 Boşluk ve projenin konumu (literatur_taramasi §7 tablosu; "ilk kez" iddiası yok).
- **Kaynaklar:** `literatur_taramasi.md` §2–§7 ve §10, `literatur.md`, `veri_seti_lead1_degerlendirme.md` kaynakçası, formdaki 9 kaynak. Hepsi Prompt 3'te Crossref ile yeniden doğrulanacak.

### 4. Veri setleri
- 4.1 Hane (IHEPC): kaynak, lisans, sütunlar, dakikalık → saatlik, eksik veri yapısı, EDA bulguları (günlük/haftalık profil, ACF 24/168, alt sayaç payları, Global_intensity korelasyonu, olağandışı dönemler). EDA yalnız train'de yapıldı (günlük 2026-10-29).
- 4.2 ELD: 370 müşteri, 160 müşteri seçimi ve gerekçesi, DST düzeltmesi, saatlik toplam.
- 4.3 LEAD1.0: 200 bina, 2016, temizlik, anomali oranı, alt türler (`gap_edge`, `frozen`, `other`), paylaşılan/tekil olaylar, site bilgisi.
- 4.4 Bölme stratejileri: hane train / val-dev / val-hold / test; ELD tarihleri; LEAD bina bölmesi 120/40/40 × 3 seed (+ site bölmesi yalnız val sağlamlık kontrolü). Pencere sayıları tabloyla.
- 4.5 Veri setlerinin sınırlılıkları (tek hane, sentetik etiket, test mevsimi; LEAD tek yıl, ticari binalar, etiket gürültüsü).
- **Kaynaklar:** `data/processed/*.parquet`, `results/eld/tables/eld_data_report.csv`, `eld_dst_fixes.csv`, `results/lead/tables/dataset_summary.csv`, `cleaning_log.csv`, `splits.csv`, `building_summary.csv`, `results/tables/eval_consistency_val.csv`, `configs/config.yaml`, `eld.yaml`, `lead.yaml`, `deney_gunlugu.md` (EDA satırları), `lead_protokol.md` §1, §3, §5.

### 5. Yöntem
- 5.1 Ön işleme: saatliğe indirgeme kuralı, eksik saat doldurma (≤3 saat interpolasyon, uzun boşluk hafta-önce, `is_imputed`), takvim öznitelikleri, öznitelik setleri A/B/C (+W1/W2), ölçekleme.
- 5.2 Sızıntı önlemleri: kronolojik bölme; fit yalnız train; hedef penceresi küme sınırını aşmaz; enjeksiyon kopyada; LEAD nedensellik, mutlak tarih yasağı, `OFFLINE_COLS` yalıtımı; ilgili pytest'ler. Kabul edilen sınırlar (interpolasyonun sonraki gözlemi kullanması; checkpoint seçiminde tam val).
- 5.3 **Sinir ağı mimarileri** (tensör boyutlarıyla, değerler config + checkpoint metadata'sından):
  - Seq2Seq-LSTM (F10-opt): encoder [B, 48, F] → (h, c); decoder [B, 24, takvim] → [B, 24]; teacher forcing yok.
  - LSTM (F5-opt): [B, 48, F] → son gizli durum → Linear → [B, 24].
  - GRU: hane F6-C ve LEAD L2 (eksiklik maskesi kanalı, [B, 48, F] → olasılık), ağırlıklı BCE.
  - LSTM-Autoencoder (A2): [B, 24, F] → encoder 64 → 32 → decoder simetrik → yeniden yapılandırma hatası; saat başına ortalama skor.
  - Diğer sinir ağları kısaca: MLP (F4), CNN-LSTM (F11); kapı denklemleri (LSTM/GRU) kısa.
- 5.4 Diğer modeller: Persistence, SN24, SN168, Ridge (F3-cal), XGBoost (F12), topluluk F13-ens; LEAD L0 kuralları (R1–R3, A0), L1 LightGBM, L-FE öznitelik grupları G0–G7, L4/L4-semi, L5, IF, L1-OFF (yalnız literatür).
- 5.5 Anomali yöntemleri: sentetik enjeksiyon (4 tip, ana ve zor senaryo, σ tabanlı büyüklük, seed listeleri); A0, A1, A2, A3 (h=1 artığı / OOF std, yumuşatma), A3 varyantları, A5; OOF std neden (in-sample sorunu).
- 5.6 **Her model neden seçildi** (2–3 cümle, hangi soruya cevap, hangi referansa karşı sınanıyor). Tablo: model → soru → referans.
- 5.7 Hiperparametre arama: küçük ızgaralar (val MAE), Optuna (train içi 3 katlı zamansal CV, TPE + MedianPruner), lookback ızgarası; LEAD Optuna (GroupKFold), L-FE ablasyonu (train CV). Denenen konfigürasyon sayısı `experiments.csv`'den sayılır.
- 5.8 Seçim kuralları ve test protokolü: hane tahmin (val MAE), anomali (val-dev olay F1, gürültü kuralı 2·std/√n, basitlik sırası, revizyon 1 ve etkisi), ELD (hane ayarları aynen), LEAD (§18.2 + §21; sinir ağı tercihi ve neden düştüğü); her veri setinde test bir kez; LEAD'de sonradan eklenen aşamalar (L-FE, seçim kuralı değişikliği, I-turu) "val sonrası, test öncesi" diye yazılır.
- **Kaynaklar:** `src/models/*.py`, `configs/*.yaml`, `models/*.pt` (metadata), `results/lead/experiments.csv`, `final_test_protokolu.md`, `lead_protokol.md`, `deney_gunlugu.md`, README §4.3–§4.9, `kod_haritasi.md`.

### 6. Deney düzeni ve metrikler
- Tahmin metrikleri: MAE, RMSE, R², MAPE* (y > 0,1 kW), sMAPE; kW ölçeği; üç seviye (h=1, 24 saat, günlük toplam).
- Anomali metrikleri: olay F1 (= block_f1; tanım ve neden), nokta P/R/F1, ROC-AUC ve PR-AUC farkı (nadir olayda PR-AUC tabanı = pozitif oranı), point-adjust neden yok; `count_f1` notu.
- LEAD metrikleri: dilim bazında ROC-AUC/PR-AUC, val F1-max eşiği, olay recall, bina bazlı F1.
- Seed'ler: model seed'leri (42, 7, 2026), enjeksiyon seed'leri, LEAD bölme seed'leri; ± değerlerinin ne olduğu (std, standart hata değil).
- Gürültü kuralı: eşleştirilmiş fark, |ort| ≤ 2·std/√n; revizyon 1 öncesi kural ve nedeni.
- Donanım ve süreler (günlükteki GPU/CPU süreleri).
- **Kaynaklar:** `src/core/metrics.py`, `anomaly_metrics.py`, `src/datasets/lead/evaluate.py`, `final_test_protokolu.md` §4, `lead_protokol.md` §11, README §4.10, `deney_gunlugu.md`.

### 7. Sonuçlar
- 7.1 Hane tahmini: val ve test yan yana; SN168'e göre kazanç; üç seviye; ufka ve saate göre hata; seed kararlılığı; "MAE'de birinci, RMSE/R²/günlük toplamda değil".
- 7.2 Hane anomali: val-dev / val-hold / test olay F1; diğer metrikler; tip bazlı recall; A0'a karşı eşleştirilmiş fark; enjeksiyonsuz testte en yüksek skorlu olaylar (açıklamalar hipotez).
- 7.3 ELD: tahmin ve anomali, hane ile yan yana; Aralık/Noel etkisi.
- 7.4 LEAD: val → test ana tablo; alt türler (taban değerleriyle); paylaşılan/tekil; bina bazlı F1; val → test sapması ve parça bileşimi; sinir ağı (L2-FE, L5-FE, L4) sonuçları ve finalin neden L1 behavior olduğu; **test sonrası gözlem** kutusu (L1-FE full; L5-FE full en yüksek nedensel genel ROC-AUC).
- 7.5 Literatür kıyası: koşul farkları sütunlu tablo (Gasparin vd.; IHEPC anomali çalışmaları; Kaggle LEAD, Tech Science, PyOD).
- 7.6 Hipotez ve hedeflerin durumu tablosu (karşılandı / kısmen / karşılanmadı, kanıt dosyası).
- **Kaynaklar:** `final_forecast_val_vs_test.csv`, `forecast_levels_{val,test}.csv`, `forecast_test_horizon.csv`, `seed_stability_val.csv`, `final_anomaly_val_vs_test.csv`, `anomaly_protocol_test*.csv`, `anomaly_test_top_events_clean.csv`, `results/eld/tables/*`, `results/lead/tables/test_*.csv`, `val_selection_v2.csv`, `lead_sonuclar.md` §5.

### 8. Tartışma
- Hane anomalisi neden 0,70'e ulaşmadı: val kış / test yaz, sabit eşik ve yıllık normalizasyon, enjekte büyüklüklerin yazın küçülmesi, desen recall düşüşü; test sonrası geliştirme deneyleri (yalnız "geliştirme deneyi" etiketiyle) ve neden kabul edilmedikleri.
- ELD neden çok daha yüksek: toplulaştırma, düzenli desen, drop tanımının mutlak olması (skoru şişirir), ELD'de arama yapılmaması (derin modeller alt sınır).
- LEAD'de genel skor yüksek, `other` düşük: genel skorun frozen/gap_edge'e bağlılığı, kısayollar (behavior seti), `other`'ın birkaç binada yoğunlaşması, 40 binalık val'in ayırt etme gücü; SHAP'te `other` için öne çıkan öznitelikler.
- Val/test farkları: hane (mevsim), ELD (tatil), LEAD (parça bileşimi; aynı yönde bütün modellerde).
- Sentetik ve gerçek etiket: ne ölçülebildi, ne ölçülemedi.
- Sinir ağları ve ağaç modelleri: hane (F13-ens ile XGBoost), ELD (XGBoost önde, ayarsız ağaç ile hanede ayarlanmış derin modeller), LEAD (L2 GRU L1'in gerisinde; L5-FE'de GRU ağırlığı iki seed'de 0).
- "Olası açıklama" etiketi: kanıtı repoda olmayan her açıklamada.
- **Kaynaklar:** `final_sonuclar.md` §1.3, §2.2, §3; `hane_vs_sebeke.md` §3–§4; `lead_sonuclar.md` §6–§7; `lead_val_ozet.md` §3, §5, §8; `results/lead/tables/fe_shap_slices.csv`, `i_shap_other.csv`; `anomaly_*.md` (geliştirme deneyi olarak).

### 9. Sınırlılıklar ve plandan sapmalar
- Sınırlılıklar: tek hane; sentetik etiket; test mevsimi; checkpoint seçiminde tam val; val-hold'un tam bağımsız olmaması; interpolasyon; ELD'de arama yok; LEAD tek yıl, 3 seed, etiket gürültüsü, kontaminasyon, L4-semi'nin val etiketiyle erken durdurulması.
- **Plandan sapmalar (form → gerçekleşen) tablosu:**
  - Dört aday yöntem uygulanmadı: Transformer–K-means, A3'te POT, nedensel LSTM-AE + POT, tahmin aralığı. Neden: gerçek etiketli veriye (LEAD) öncelik verildi; hane anomali geliştirmesi 2026-11-25'te donduruldu (`gelistirme_protokolu.md` başlığı).
  - LEAD eklendi (formda yok); ELD formda yok.
  - Lookback: plan 168, final 48 (F8).
  - Planda GRU artığı → final A3 artığı Seq2Seq'ten.
  - LEAD'de L3 eğitilmedi; LSTM-AE LEAD'de kullanılmadı (gerekçe `lead_protokol.md` §8); seçim kuralı val sonrası değişti (§18).
  - v2 taban kanalı: formda test sonuçlarıyla yer alıyordu; ders dışından bir öğretim üyesinin önerisi; main'e birleştirilmedi; raporda nasıl yer alacağı **karar bekliyor** (Çelişki 2).
- **Kaynaklar:** `oneri_formu_v1_sunulan.docx` §6.13, `gelistirme_protokolu.md`, `deney_gunlugu.md` (2026-11-25 v2 satırı), `lead_protokol.md` §8, §17, §18, README §1.

### 10. Sonuç ve gelecek çalışmalar
- Her araştırma sorusuna bir paragraf cevap; hedef durumu (7.6 tablosuna atıf).
- Ana dersler: toplulaştırma etkisi; tek val kümesinin ayırt etme gücü (LEAD); eşik aktarımı (hane).
- Gelecek: mevsime duyarlı normalizasyon; rolling-origin; bina bazlı gruplu CV ile seçim; uygulanmayan dört aday; olasılıksal tahmin; görülmemiş veride bağımsız doğrulama (ELD'nin kullanılmamış 210 müşterisi).
- **Kaynaklar:** `final_sonuclar.md` §2.2, `lead_sonuclar.md` §7, `gelistirme_protokolu.md` §3, `literatur_taramasi.md` §9.

### 11. Kaynakça
- IEEE biçimi, metinde [n]; yalnız Prompt 3'te Crossref ile doğrulanmış kaynaklar (`docs/rapor/kaynakca.md`).
- Veri setleri (UCI IHEPC, UCI ELD, Kaggle LEAD, Open-Meteo/ERA5 kullanılırsa) resmi URL + erişim tarihi.

### Ekler
- A. Hiperparametre tabloları (hane, ELD, LEAD).
- B. Demo ekran görüntüleri (`docs/sunum/yedek/`, 6 görüntü).
- C. Yeniden üretim komutları (README §4.14, §5; Release v3.0-final; `scripts/verify_frozen_results.py`).
- D. Ekip katkıları (rehber §9 metni aynen).
- E. (İsteğe bağlı) denenen konfigürasyonların listesi (`results/experiments.csv`).

---

## 2. Planlanan görseller (27)

Hepsi `scripts/build_report_assets.py` ile `docs/rapor/figures/` altına 300 dpi üretilecek. "Var" sütunu, aynı içerikte `results/` altında hazır bir figür olup olmadığını gösterir; varsa ya o veriyle aynı stilde yeniden çizilecek ya da (veri kaynağı yoksa) olduğu gibi kullanılacak.

| # | Görsel | Ne gösterecek | Kaynak dosya | Var |
|---|---|---|---|---|
| G1 | Sistem akış diyagramı | Veri → ön işleme → bölme → tahmin → artık → anomali skoru → eşik; üç veri seti kolu | README §1, `kod_haritasi.md` (çizim) | — |
| G2 | Seq2Seq-LSTM mimarisi | Encoder/decoder, gelecek takvim girdisi, 48 → 24, tensör boyutları | `configs/optuna_seq2seq_best.yaml`, `src/models/seq2seq.py`, `models/F10-opt_best.pt` metadata | — |
| G3 | LSTM mimarisi (F5-opt) | [B, 48, F] → 2 katman → son gizli durum → Linear(24) | `configs/optuna_lstm_best.yaml`, `src/models/lstm.py` | — |
| G4 | GRU mimarileri | Hane F6-C ve LEAD L2 (eksiklik maskesi kanalı, olasılık çıktısı) | `src/models/gru.py`, `src/models/lead_classifiers.py`, `results/lead/experiments.csv` (`params`) | — |
| G5 | LSTM-Autoencoder (A2) | 24 saatlik pencere, 64 → 32 → simetrik decoder, skorun saatlere dağıtılması | `configs/config.yaml` (`ae`), `src/models/autoencoder.py` | — |
| G6 | Artık tabanlı skor akışı | h=1 tahmin → \|artık\| → OOF std (saat × gün) → yumuşatma → eşik | `src/models/residual_detector.py`, `final_test_protokolu.md` §2 | — |
| G7 | Hane günlük/haftalık örüntü | Saat × gün ısı haritası + hafta içi/sonu profil (yalnız train) | `data/processed/hourly.parquet` | `eda_heatmap_hour_dow.png`, `eda_daily_profile.png` |
| G8 | Hane ACF | 24 ve 168 gecikme tepeleri (train) | `data/processed/hourly.parquet` | `eda_acf.png` |
| G9 | Üç veri setinden örnek seri | Hane bir hafta; ELD bir hafta; LEAD bir bina (alt tür renkli) | `hourly.parquet`, `eld_hourly.parquet`, `lead_clean.parquet` | — |
| G10 | Bölme zaman çizelgesi | Hane train / val-dev / val-hold / test; ELD train / val / test | `configs/config.yaml`, `configs/eld.yaml` | `eda_split_scheme.png` (yalnız hane) |
| G11 | LEAD bina bölmesi şeması | 3 seed × 120/40/40; bina listeleri | `results/lead/tables/splits.csv` | — |
| G12 | Kayıp eğrileri | F10-opt ve F5-opt train/val (3 seed) | `results/tables/F10-opt*_training_history.csv`, `F5-opt*_training_history.csv` | `*_learning_curve.png` |
| G13 | Tahmin modelleri karşılaştırması | Test MAE (hata çubuklu) ve SN168'e göre kazanç; val ve test yan yana | `results/tables/final_forecast_val_vs_test.csv` | — |
| G14 | Ufka göre MAE | h=1…24, hane ve ELD | `results/tables/forecast_test_horizon.csv`, `results/eld/tables/forecast_test_horizon.csv` | `F_final_test_mae_by_horizon.png`, `ELD-F_final_test_mae_by_horizon.png` |
| G15 | Tahmin örneği (bir hafta) | Gerçek, F13-ens ve SN168; test döneminde 7 ardışık gün öncesi tahmin | Kayıtlı tahmin dizisi yok → **yalnız kayıtlı checkpoint'lerle çıkarım** (`models/F10-opt_best.pt`, `models/F5-opt_best.pt`; ağırlıklar `results/tables/F13-ens_weight_grid_val.csv`); eğitim yok, metrik hesaplanmaz, grafikten rapora sayı aktarılmaz (kullanıcı kararı 2026-11-28) | demo ekranı (yedek) |
| G16 | Sentetik anomali türleri | 4 tipin aynı seri kopyasında örneği (ana senaryo) | `src/core/inject_anomalies.py` + `hourly.parquet` (val kopyası, seed config'ten) | — |
| G17 | Hane anomali: dönemlere göre olay F1 | val-dev / val-hold / test, yöntem başına, ana ve zor | `results/tables/final_anomaly_val_vs_test.csv` | `P_val_event_f1_dev_vs_hold.png` (yalnız val) |
| G18 | Tip bazlı olay recall'ü | spike / drop / seviye / desen, üç dönem | `results/tables/anomaly_protocol_test.csv`, `anomaly_protocol_val.csv` | `A0-A3_val_type_recall.png` (eski protokol) |
| G19 | Hane ve şebeke karşılaştırması | MAPE*, R², olay F1, PR-AUC yan yana | `results/eld/tables/hane_vs_sebeke_forecast.csv`, `hane_vs_sebeke_anomaly.csv` | — |
| G20 | LEAD alt tür örnekleri | `gap_edge`, `frozen`, `other` için birer örnek pencere | `lead_clean.parquet` + `src/datasets/lead/features.py::evaluation_labels` | `lead_review_anomaly_*.png` |
| G21 | LEAD val → test | Model başına `other` ve genel PR-AUC, val/test oklu (dumbbell) | `results/lead/tables/test_summary_val_vs_test.csv` | — |
| G22 | LEAD alt tür bazında PR-AUC | Dilim × model, taban çizgisiyle | `results/lead/tables/test_results.csv` | — |
| G23 | LEAD ROC ve PR eğrileri | Final ve karşılaştırma modelleri, genel ve `other` | `results/lead/scores/*.npy` + `lead_clean.parquet` + `splits.csv` (yalnız eğri hesabı, eğitim yok) | — |
| G24 | Sinir ağları ve diğer modeller | Her veri setinde en iyi sinir ağı ile en iyi diğer model | hane: `final_forecast_val_vs_test.csv`; ELD: `results/eld/tables/forecast_test_results.csv`; LEAD: `test_results.csv` | — |
| G25 | SHAP özeti (LEAD) | Dilim başına en önemli öznitelikler; `other` için I-turu SHAP | `results/lead/tables/fe_shap_slices.csv`, `i_shap_other.csv` | — |
| G26 | Literatür kıyası | Bizim değerimiz ile literatür; koşul farkı etiketli | `lead_sonuclar.md` §5; `literatur_taramasi.md` §5.1 (**Açık soru 4**) | — |
| G27 | LEAD bina bazlı F1 dağılımı | Model başına kutu grafiği | `results/lead/tables/test_building_f1.csv` | — |

(Zorunlu en az 12; G15, G26 açık sorulara bağlı. Rapora sığmayanlar eke alınır.)

---

## 3. Planlanan tablolar

| # | Tablo | Kaynak dosya |
|---|---|---|
| T1 | Veri setleri özeti (satır, dönem, eksik/doldurulan, bina/müşteri, anomali oranı) | hane: **Açık soru 5**; `results/eld/tables/eld_data_report.csv`; `results/lead/tables/dataset_summary.csv`, `cleaning_log.csv` |
| T2 | Bölme tablosu (tarihler, saat ve pencere sayıları) | `configs/config.yaml`, `eld.yaml`, `results/tables/eval_consistency_val.csv`, `forecast_test_results.csv`, `results/lead/tables/splits.csv` |
| T3 | Model → cevapladığı soru → referans | `README.md` §1, §4.6; `lead_protokol.md` §8 |
| T4 | Hiperparametreler (final modeller) | `configs/optuna_*_best.yaml`, `configs/config.yaml`, `models/*.pt` metadata, `results/lead/experiments.csv` |
| T5 | Denenen konfigürasyon sayısı ve hesaplama süresi | `results/experiments.csv`, `results/lead/experiments.csv`, `deney_gunlugu.md` |
| T6 | Hane tahmin: val ve test, bütün modeller | `results/tables/final_forecast_val_vs_test.csv` |
| T7 | F13-ens üç seviye | `results/tables/forecast_levels_val.csv`, `forecast_levels_test.csv` |
| T8 | Anomali yöntem seçimi (val-dev, revizyon 1 öncesi/sonrası) | `results/tables/anomaly_protocol_selection.csv`, `final_test_protokolu.md` §5–§5a |
| T9 | Hane anomali: val-dev / val-hold / test olay F1 ve diğer metrikler | `results/tables/final_anomaly_val_vs_test.csv`, `anomaly_protocol_test.csv` |
| T10 | A0'a karşı eşleştirilmiş fark | `results/tables/anomaly_protocol_test_paired_vs_A0.csv` |
| T11 | Enjeksiyonsuz testte en yüksek skorlu bloklar | `results/tables/anomaly_test_top_events_clean.csv` |
| T12 | Hane ve şebeke (tahmin + anomali) | `results/eld/tables/hane_vs_sebeke_forecast.csv`, `hane_vs_sebeke_anomaly.csv` |
| T13 | LEAD ana tablo: val ve test | `results/lead/tables/test_summary_val_vs_test.csv` |
| T14 | LEAD alt türler ve paylaşılan/tekil (test) | `results/lead/tables/test_results.csv` |
| T15 | LEAD seçim adımları (C1, C2, sinir ağı tercihi, basitlik) | `results/lead/tables/val_selection_v2.csv` |
| T16 | LEAD L-FE ablasyonu (seed başına seçilen gruplar) | `results/lead/tables/fe_ablation.csv` |
| T17 | LEAD parça bileşimi (val/test) | `results/lead/tables/test_split_composition.csv` |
| T18 | Sinir ağları ve ağaç modelleri (üç veri seti) | T6, T12, T13 kaynakları |
| T19 | Literatür kıyası (koşul farkları sütunlu) | `lead_sonuclar.md` §5, `literatur_taramasi.md` §5.1, §6.1 |
| T20 | Hipotez / hedef durumu | T6, T9, T13 kaynakları; form §5 |
| T21 | Plandan sapmalar | `oneri_formu_v1_sunulan.docx`, `gelistirme_protokolu.md`, `lead_protokol.md` |
| T22 | Test sonrası gözlemler (etiketli, ayrı kutu) | `lead_sonuclar.md` §7, `results/lead/tables/test_results.csv`, `results/tables/a6_val_summary.csv` |

---

## 4. Emin olamadığım ya da çelişen bilgiler

**1. "L1-FE full" mi, "L5-FE full" mi? (kullanıcının sorusu) → İkisi de doğru, farklı şeyleri söylüyorlar.**
- Bakılan dosyalar: `results/lead/tables/test_results.csv` (bina bölmesi, 3 seed ortalaması, betikle hesaplandı) ve `docs/lead_sonuclar.md` §1 ve §7.
- `lead_sonuclar.md` §7 ("Test sonrası gözlem") **L1-FE full**'ü final modelle (L1 behavior) karşılaştırıyor: testte `other` PR-AUC 0.120'ye karşı 0.051, genel PR-AUC 0.819'a karşı 0.646.
- `test_results.csv`'de testteki en yüksek **nedensel** genel ROC-AUC **L5-FE full** (0.956); L1-FE full 0.954, L1-OFF 0.972 (offline, nedensel değil). `other` PR-AUC'de de en yüksek nedensel değer L5-FE full (0.125).
- Sonuç: rehberdeki iki ifade çelişmiyor. CLAUDE.md'ye kural, `lead_sonuclar.md` §7'deki adla (L1-FE full) yazıldı; L5-FE full ayrıca örnek olarak eklendi. Raporda ikisi de "test sonrası gözlem" kutusunda yer alacak. Not: L5-FE full iki seed'de L1-FE ile aynı model (`lead_val_ozet.md` §3, w_L1 = 1).

**2. Hocaya sunulan form v2 test sonuçlarını içeriyor (en önemli çelişki).**
- Form §3, §4, §5 (H3) ve §6.9–6.10'da "A3 + taban v2" için **test** olay F1 değerleri var (ana 0,384 → 0,506; zor 0,318 → 0,460) ve kaynak olarak `anomaly_v2_floor_test_*.csv`, `docs/v2_entegrasyon_sonuc_ozeti.md`, commit `a3c9fe8` gösteriliyor.
- Bu dosyalar main'de **yok**. `docs/README.md` bunları "kaynak alınmaz" listesine koyuyor; `deney_gunlugu.md` (2026-11-25) `a3c9fe8`'in birleştirilmediğini yazıyor.
- Form v2'nin ders dışından bir öğretim üyesinin önerisi olduğunu **söylemiyor**.
- Sonuç: Rapor kuralı 1 gereği bu sayılar rapora giremez (results/'ta yok). Ama hoca formda bu sayıları gördü. **Karar gerekiyor:** raporda "formda bildirilen v2 test değerlendirmesi birleştirilmedi, test sonrası ek analizdi, sayıları final sonuç değildir" diye sayısız mı anılsın, hiç mi anılmasın?

**3. Proje başlığı.**
- Form: "Enerji Tüketiminde Anomali Tespiti ve Kısa Vadeli Talep Tahmini". README §6.2 "kesinleşen başlık": "Derin Öğrenme ile Hane ve Şebeke Düzeyinde 24 Saatlik Elektrik Talep Tahmini ve Tahmin Artığı Tabanlı Tüketim Anomalisi Tespiti" (LEAD'i kapsamıyor). Rapor başlığı hangisi olacak?

**4. Rapor biçimi ve şablon.**
- `docs/oneri_formu/sablon.docx` bir **öneri formu** şablonu, rapor şablonu değil (README §7: "Resmî şablon yayımlanınca aktarılacak").
- README §6.1 ve CLAUDE.md "Arial 9 punto" diyor; `sablon.docx` ve sunulan form `Times New Roman` (stillerde w:ascii) kullanıyor. Tema yazı tipi ayrıca kontrol edilmeli. Ders için ayrı bir rapor şablonu ve sayfa sınırı var mı?

**5. Hane veri özeti için `results/` dosyası yok.**
- Satır (34.589), doldurulan saat (432) gibi sayılar `results/` altında bir tabloda değil; `deney_gunlugu.md`'de ve verinin kendisinde var. Rapor kuralı 1'e göre bu sayılar `data/processed/hourly.parquet`'ten betikle hesaplanıp `docs/rapor/tables/`'a yazılabilir mi? (Prompt 2 "results/ ve data/ okusun" diyor; kural 1 ise "results/ veya docs/*_sonuclar.md" diyor.)

**6. Tahmin örneği görseli (G15) için kayıtlı tahmin dizisi yok.**
- `results/predictions/` git'e ve Release'e girmiyor. Bir haftalık "gerçek vs tahmin" grafiği için iki yol var: (a) kayıtlı checkpoint'lerle **çıkarım** (eğitim değil; demo da böyle yapıyor), (b) demo ekran görüntüsü. Hangisi kabul?
- **Karar (kullanıcı, 2026-11-28):** kayıtlı tahmin varsa o; yoksa yalnız kayıtlı model dosyalarıyla tahmin üretilir. Model eğitilmez, metrik hesaplanmaz, bu grafikten rapora sayı aktarılmaz; `docs/rapor/figures/README.md`'de belirtilir.

**7. Literatür kıyas görseli (G26).**
- Gasparin vd. sayıları `literatur_taramasi.md`'de; bu dosya `docs/*_sonuclar.md` değil. Kural 1 bunlara izin veriyor mu? (Literatür sayısı bizim sonucumuz değil; kaynağı makale.)

**8. H3'ün PR-AUC kısmı: final yöntem A0'dan iyi, ama IF ve LSTM-AE'den değil.**
- README §6.2 H3: "En iyi derin yöntemin PR-AUC'si z-skor ve IF'den yüksek; F1 ≥ 0,70".
- `results/tables/anomaly_protocol_test.csv` (test, ana): PR-AUC A0 0,148, A1 (IF) 0,316, A2 (LSTM-AE) 0,329, A3-s2s-norm 0,241.
- README ve `final_sonuclar.md` yalnız A0 ile kıyaslıyor ("PR-AUC'de A0'ın üzerinde"). Raporda "A3 PR-AUC'de referanslardan iyi" denemez. H3'ün PR-AUC parçası A2 ile (derin yöntem) karşılanmış görünüyor; ancak A2 penceredeki sonraki saatleri de kullanıyor (form §6.7: "çevrimdışı karşılaştırma"). Nasıl yazılacağı onaylanmalı.

**9. Hipotez ve hedef adları çakışıyor.**
- README §6.2'de hipotezler H1–H3, hedefler de H1–H5. Formda hedefler H1–H4. Raporda hipotezler "Hp1…" ya da "AS1/H1" gibi ayrı adlandırılmalı. Ayrıca AS2/H2 ("GRU benzer doğruluğu daha az süre/parametreyle sağlar") için süre kıyası güvenilir değil: F5 ve F6 farklı donanımda koştu (`deney_gunlugu.md` 2026-10-30: GRU CPU'da). Bu hipotez "sınanamadı" mı yazılmalı?

**10. Hiperparametre tablosu: README §4.7 eski varsayılanlar.**
- README §4.7 ve `config.yaml` (`lookback: 168`, `hidden: 64`, MSE, lr 1e-3) planlanan varsayılanlar. Final F5-opt/F10-opt değerleri Optuna'dan (`configs/optuna_*_best.yaml`, `deney_gunlugu.md` 2026-10-31). Raporda final değerler kullanılacak; README §4.7 "başlangıç ayarı" diye anılacak.

**11. Güncel olmayan README cümleleri.**
- README başı ve §4.1: LEAD "eklenecek", "Veri henüz indirilmedi"; `literatur_taramasi.md` §7: "168 sa → 24 sa". Raporda güncel hâl (LEAD tamamlandı; lookback 48) kullanılacak. README'nin düzeltilmesi ayrı iş (Şeyda'ya bildirilmeli).

**12. Ekip katkıları farklı yazılmış.**
- README §2.1: İP3 tahmin modelleri (LSTM, Seq2Seq, XGBoost, topluluk) Dilara'nın ana sorumluluğu. Rehber §9 (Şeyda ile kararlaştırılan metin): "tahmin ve anomali modellerinin geliştirilmesi" Şeyda'da. Günlükteki Aşama 1–5 kararları da Şeyda imzalı. Rapor rehber §9 metnini aynen kullanacak; README farkı bilgi için not edildi.

**13. v2 / taban kanalının sınırı.**
- `docs/README.md`, A6-dual ve A6-dual+taban'ı "v2 ile ilgili her şey" altında sayıyor. Ancak A6-dual'da taban kuralı yok (yalnız ham + yumuşatılmış A3). "Ders dışından öğretim üyesi önerisi" notu yalnız taban kuralı içeren varyantlara mı (A6-dual+taban, `anomaly_floor_channel.md`), yoksa bütün A6 ailesine mi yazılacak?

**14. Doğrulanması gereken kaynaklar (Prompt 3'e).**
- IHEPC veri setinin yılı (DataCite 2006 / UCI 2012).
- Tech Science (*Energy Engineering*, c. 123, s. 3): yazar, yıl, sayfa.
- Formdaki üç kaynak `literatur_taramasi.md`'de yok: Sudheera vd. (ICITIIT 2023), Schmidl vd. (VLDB 2022), Semmelmann vd. (2022). Formda [4] Schmidl hem LSTM-AE hem IF için atıf; uygunluğu kontrol edilmeli.
- Malhotra vd. (ESANN 2015) ve σ tabanlı enjeksiyon için atıf (README §4.9'da "KAYNAK YER TUTUCUSU").
- ERA5 künyesi (Hersbach vd., 2020), W1/W2 anılırsa.

**15. Küçük tutarsızlıklar (raporda doğru olan kullanılacak).**
- Form "dört sayfalı demo"; güncel demo beş sayfa (LEAD sayfası eklendi).
- Formda A2 "çevrimdışı" deniyor; `final_sonuclar.md` A2'yi bu notsuz karşılaştırıyor. Raporda A2'nin pencere içi sonraki saatleri kullandığı belirtilecek.
- "Olay F1" ile `block_f1` aynı ölçüt; README `count_f1`'in de olduğunu ve daha düşük çıktığını söylüyor. Raporda tek ad ("olay F1") ve tanımı; `count_f1` dipnotta.

---

## 5. Onay için sorular (özet)

1. Çelişki 2: formdaki v2 test sayıları raporda sayısız mı anılsın, hiç mi anılmasın?
2. Çelişki 3: rapor başlığı.
3. Çelişki 4: rapor şablonu, yazı tipi ve sayfa sınırı.
4. Çelişki 5–7: hane veri özeti `data/`'dan betikle hesaplanabilir mi; G15 için checkpoint'le çıkarım kabul mü; literatür sayıları `literatur_taramasi.md`'den alınabilir mi?
5. Çelişki 8–9: H3'ün PR-AUC kısmı ve AS2/H2 nasıl işaretlensin?
6. Çelişki 13: öğretim üyesi notunun kapsamı.
