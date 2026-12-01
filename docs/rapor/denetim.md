# Final rapor denetimi (Prompt 5)

Tarih: 2026-11-29 · Denetlenen dosya: `docs/rapor/final_rapor.md` (şablon `final_rapor_sablon.md`, üretici `scripts/build_report_text.py`)
Denetim betiği: `python scripts/audit_report.py` (yeniden çalıştırılabilir; model eğitmez, `results/` değiştirmez). Aşağıdaki sayımlar bu betiğin düzeltmelerden sonraki son çıktısıdır.

## Özet

| Kontrol | Sonuç |
|---|---|
| 1. Sayı ↔ kaynak | 448 sayı–kaynak çifti. Doğrudan bir CSV'ye dayanan 289 sayının **289'u** kaynak CSV'de bağımsız olarak bulundu, **0 uyuşmazlık**. Kalanlar config, model kaydı, `data/` ya da betikle türetilmiş değerlerdir (aşağıda). |
| 1b. Kaynak yorumu olmayan sayı | 3 gerçek eksik bulundu ve düzeltildi. Kalan 62 sayı tanım ya da kimliktir (aşağıda). |
| 2. Atıflar | 70 kaynakça girişi, metinde 70 farklı atıf. Kaynakçada olmayan atıf yok; metinde anılmayan kaynak yok; numaralar ilk geçiş sırasında. |
| 3. Şekil ve tablolar | 23 şekil, 18 tablo. Hepsi metinde anılıyor, numaralar sıralı, ilk anılış sırası doğru. |
| 4. Rapor kuralları 1–8 | Sekizi de sağlanıyor (tablo aşağıda). |
| 5. `savunma_sorulari.md` ile çelişki | Raporda düzeltme gerektiren bir çelişki yok. Bir gerilim yumuşatıldı. Savunma dosyasında bir madde güncel değil. |
| 6. Terim tutarlılığı | İki adlandırma birleştirildi. `block_f1` raporda hiç geçmiyor; tek ad "olay F1". |

## 1. Sayı ↔ kaynak

**Yöntem.** `build_report_text.py` her sayıyı kaynağından okur ve yanına `<!-- kaynak: ... -->` yazar. Denetim betiği bu sayıları **ayrı bir yoldan** sınar. Rapordaki metin sayısı (ör. `0,406`) geri çözülür ve yorumdaki CSV dosyasının bütün sayısal hücrelerinde, yazılan ondalık basamağa göre yuvarlama toleransıyla aranır. Yüzdeler için ×100 de denenir.

**Sonuç.** 289 / 289 bulundu.

**İlk çalıştırmada bulunamayan 12 sayı ve nedenleri:**
- **Uyuşmazlık değildi.** İngilizce özetteki noktalı ondalıklar (3 sayı) betikte yanlış çözülüyordu; denetim betiği düzeltildi.
- **Kaynak yorumu düzeltildi (9 sayı).** Bunlar betikle türetilmiş değerlerdi ama kaynak yorumu bunu söylemiyordu:
  - LEAD parça başına bina sayısı (40);
  - parça bileşiminin 3 seed ortalaması.
  
  Yorumlar "betikle" diye düzeltildi. 3 seed ortalamaları ayrıca `docs/lead_sonuclar.md` §6.1'deki elle yazılmış ortalamalarla karşılaştırıldı ve hepsi aynı çıktı. Örnek: frozen payı 0,570 → 0,655; `other` tabanı 0,0073 → 0,0050.

**CSV dışı kaynaklar (159 sayı).** Bu sayılar ayrı denetlendi:
- `configs/*.yaml` (tasarım ayarları) ve model kayıtları (parametre sayıları, tensör boyutları);
- `data/` üzerinden betikle hesaplanan EDA ve dönem ortalamaları. Bunlar Prompt 2'de deney günlüğüyle karşılaştırıldı ve eşleşti;
- hedefler (H2, H3) ve literatür değerleri (Kaggle 0,9866; Buaprakhong 0,952; PyOD 0,40–0,43; Shaqour 479 konut).

**Kaynak yorumu eksik olan sayılar (düzeltildi):**

| Yer | Sayı | Düzeltme |
|---|---|---|
| Özet, Abstract, 1.2 | 160 (müşteri) | `{{sayi:eld_musteri_secilen}}` yer tutucusu (`results/eld/tables/eld_data_report.csv`) |
| 2.1 | 479 (konut) | Literatür değeri olarak kaynak yorumu eklendi (Shaqour vd. 2022, `literatur_ozetleri.md` YN23) |

**Yorumsuz kalan 62 sayı.** Bunlar sonuç değil, tanım ya da kimliktir:
- görevin ufku "24 saat" ve "24 saatlik" (15 kez);
- model adları (Seasonal Naive 24/168);
- seed numaraları (42, 7, 2026);
- tarih ve dönemler (2006–2010, 2022–2026, 25 Kasım 2026, 08–20 saatleri);
- madde numaraları ((1)–(4), revizyon 1);
- alt sayaç adları (alt sayaç 1–3);
- veri ve donanım adları (Building Data Genome 2, RTX 2050, LEAD1.0);
- formül sabitleri (1 − zₜ, C + 1).

## 2. Atıflar

- Metindeki her `[n]`'nin kaynakçada karşılığı var. Kaynakçadaki her giriş metinde en az bir kez anılıyor. Kaynakça yalnız atıf yapılan kaynaklardan otomatik oluşturulduğu için bu yapı gereğidir.
- **Yıl kuralı.** 2. bölümde atıf yapılan 64 kaynağın 48'i (%75,0) 2022–2026 yayınıdır.
- **2. bölümdeki 2022 öncesi 16 kaynak:**
  - Yöntem ve araç özgün kaynakları: LSTM, GRU/Seq2Seq, Chung vd., XGBoost, LightGBM, Isolation Forest, SHAP (2), Malhotra 2015 ve 2016, Hundman 2018.
  - Veri seti künyeleri: ASHRAE GEPIII ve BDG2.
  - Değerlendirme yöntemi kaynakları: Bergmeir vd. 2018 (CV geçerliliği), Hyndman ve Koehler 2006 (MAPE).
  - **Kim ve Cho 2019 (CNN-LSTM, IHEPC):** Bir uygulama çalışmasıdır, yöntemin özgün makalesi değildir. Prompt 3'te kullanıcı kararıyla tutulmuştur ve F11 CNN-LSTM'nin dayanağıdır. **Bilgi için işaretlendi, değiştirilmedi.**
- Zhang vd. 2021 (LT33) yalnız 8.2'de anılıyor. Rubasinghe vd. 2024 (YN04) yalnız mimari kaynağı olarak anılıyor (2.1 ve 4.3).

## 3. Şekil ve tablolar

- **Şekil 1–23:** Her birinin numaralı alt yazısı var ve metinde anılıyor. Numaralar ilk anılış sırasına göre veriliyor.
- **Tablo 1–18:** Aynı biçimde.
- G21'in alt yazısında "final model değildir" uyarısı var. G11'in alt yazısında "bu grafikten sayı alınmamıştır" notu var.

## 4. Rapor kuralları 1–8

| Kural | Durum | Kanıt |
|---|---|---|
| 1. Hiçbir sayı elle yazılmaz | Sağlanıyor | Bütün sonuç ve veri sayıları yer tutucuyla betikten geliyor. Bu denetimde bulunan iki eksik (160, 479) düzeltildi. Kalan yorumsuz sayılar tanım ya da kimlik (§1). |
| 2. Model eğitilmez, test çalıştırılmaz, `results/` değişmez | Sağlanıyor | Rapor betikleri yalnız okur. G11 yalnız kayıtlı checkpoint'lerle çıkarım yapar. |
| 3. Yalnız doğrulanmış kaynak | Sağlanıyor | Atıflar yalnız `kaynakca.md`'den. Çıkarılan bir kaynağa atıf yapılırsa betik hata veriyor. |
| 4. v2 taban kanalı ders dışından bir öğretim üyesinin önerisi olarak anılır | Sağlanıyor | 6.5 (A6-dual+taban), 8.2 paragrafı ve sapma tablosu, T08 notu. Kapsam yalnız taban kuralı (kullanıcı kararı). |
| 5. Test sonrası gözlemler etiketli | Sağlanıyor | 6.5 "Test sonrası gözlemler" ve T08: L1-FE full, L5-FE full, A6-dual (val-hold). Ayrıca G21 ve 6.4'teki L4 cümlesi. |
| 6. Dört aday yöntem "Plandan sapmalar"da | Sağlanıyor | 8.2 metni ve sapma tablosunun ilk satırı. |
| 7. Abartı yok; karşılanmayan hedef açıkça yazılır | Sağlanıyor | H3 "Karşılanmadı" (Özet, 6.2, 6.6, 9). Kanıtı olmayan açıklamalar "olası açıklama" diye işaretli. |
| 8. Mimariler tensör boyutlarıyla; LEAD finalinin neden LightGBM olduğu | Sağlanıyor | 4.3 (F10-opt, F5-opt, F6-C, L2, A2 boyutları), 4.9 (seçim kuralının işleyişi). |

## 5. `docs/savunma_sorulari.md` ile karşılaştırma

Savunma dosyası, tarihli oturum kayıtlarından derlenmiştir ve kendi notuna göre "maddelerdeki sayılar o günün sonuçlarıdır". Karşılaştırma bu notla birlikte yapıldı.

| Konu | Savunma dosyası | Rapor | Değerlendirme |
|---|---|---|---|
| Gürültü kuralı | 2026-10-31: "Kural sonuçlar görülmeden konduğu için değiştirmedim" | 4.9: kural revizyon 1 ile değiştirildi; val-hold tam bağımsız değil | Savunma maddesi revizyondan **önceki** bir güne ait. Rapor, `final_test_protokolu.md` §5a ile uyumlu. **Savunma dosyası güncellenebilir** (dosyaya dokunulmadı). |
| L4 ve `other` dilimi | 2026-11-25: "`other` anomalileri tahmin hatasıyla zaten zor ayrılıyor" (val) | 6.4: L4 testte `other` diliminde en yüksek olay duyarlılığını veriyor | Gerilim vardı. **Rapor düzeltildi.** Testte kesinliğin düşük olduğu, val'de L4'ün ayırt edilemediği ve bunun test sonrası bir gözlem olduğu eklendi. |
| Toplulaştırma | "160 müşterinin toplamında bireysel dalgalanmalar birbirini dengeler" | 7: aynı açıklama "olası açıklama" olarak | Çelişki yok; rapor daha temkinli. |
| A0'ın kazanması (2026-10-31) ve eski PR-AUC/ROC-AUC sayıları | Erken protokol (A-1–A-5) sonuçları | Final protokol sonuçları | Çelişki değil; farklı aşamaların sonuçları. |
| SHAP (`other`), L1-FE ve final model, Kaggle kıyası, XGBoost'un şebekede önde olması, v2'nin test sonucunun final sayılmaması, H3 | — | — | Uyumlu. |

## 6. Terim tutarlılığı

Sayımlar kaynakça ve HTML yorumları dışında yapıldı.

| Kavram | Kullanım | İşlem |
|---|---|---|
| Olay F1 | "olay F1" 24 kez; `block_f1` 0; "event F1" 2 (yalnız İngilizce Abstract) | Tutarlı. `count_f1`, 5.2'de "olay sayımlı F1" adıyla ayrıca tanımlı. |
| LSTM-Autoencoder | Önce "LSTM-Autoencoder" 13, "LSTM-AE" 4 | **Birleştirildi:** metin ve elle yazılan tablolarda "LSTM-Autoencoder" kullanılıyor (sapma tablosu, tür tablosu). Kalan bir "LSTM-AE", betikle üretilen bir tablodaki model etiketidir. |
| doğrulama / val | Metinde "doğrulama"; "val" yalnız `docs/rapor/tables/` tablolarının sütun başlıklarında | Tutarlı. val-dev ve val-hold 3.4'te tanımlı adlardır. |
| Seasonal Naive / SN168 / mevsimsel naif | "Seasonal Naive 168" model adı; SN168 kısaltması 6.1'de tanıtılıyor | Tutarlı. |
| davranışsal / `other`; donmuş / frozen; boşluk kenarı / gap_edge | 3.3'te iki ad birlikte tanımlanıyor, sonra birlikte kullanılıyor | Tutarlı. |

## Yapılan düzeltmeler (bu denetimde)

1. Özet, Abstract ve 1.2: "160 müşteri" yer tutucuya bağlandı.
2. 2.1: "479 konut" için literatür kaynak yorumu eklendi.
3. `build_report_text.py`: iki kaynak yorumu "betikle" diye düzeltildi (LEAD parça bina sayısı, bileşim ortalaması).
4. 6.4: L4 cümlesi yumuşatıldı. Kesinlik ve val değeri eklendi, "test sonrası gözlem" diye etiketlendi (`savunma_sorulari.md` ile gerilim).
5. "LSTM-AE" → "LSTM-Autoencoder" (sapma tablosu iki satır, tür tablosu bir satır).
6. Yeni betik: `scripts/audit_report.py` (bu denetim).

## Açık kalan (bilgi için)

- Kim ve Cho 2019, yıl kuralının özgün yöntem/veri istisnasına tam uymuyor. Prompt 3'te tutulmuştu; değiştirilmedi.
- `docs/savunma_sorulari.md` içindeki gürültü kuralı maddesi güncel değil. Dosya "oturum kayıtlarından olduğu gibi" derlendiği için dokunulmadı.
