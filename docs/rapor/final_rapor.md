# Enerji Tüketiminde Anomali Tespiti ve Kısa Vadeli Talep Tahmini

<!-- Bu dosya scripts/build_report_text.py ile docs/rapor/final_rapor_sablon.md'den üretilmiştir; elle düzenlenmez. -->

**YMÜ425 – Uygulamalı Sinir Ağları · 2026–2027 Güz · Fırat Üniversitesi**
Dilara YILDIRIM (230290018) · Şeyda ALTIN (230290046)

## Özet

Bu çalışmada elektrik tüketimi için iki soru birlikte ele alınmıştır: gelecek 24 saatte ne kadar tüketim olacağı ve gözlenen tüketimin ne zaman olağandışı olduğu. Ana veri olarak bir hanenin dakikalık ölçümleri (UCI IHEPC) saatliğe indirgenmiş ve kronolojik olarak eğitim, doğrulama ve test kümelerine ayrılmıştır. Tahmin için Seq2Seq-LSTM ve LSTM'nin ağırlıklı topluluğu (F13-ens) seçilmiş; seçim yalnız doğrulama kümesinde yapılmış, test kümesi bir kez kullanılmıştır. F13-ens testte 0,4062<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW ortalama mutlak hata vermiş ve haftalık mevsimsel naif yönteme göre hatayı %26,0<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> azaltmıştır. Anomali için tahmin artığının saat ve gün bağlamında normalize edildiği A3-s2s-norm yöntemi seçilmiş, gerçek etiket olmadığından kontrollü sentetik anomalilerle değerlendirilmiştir. Bu yöntemin testteki olay F1 değeri 0,384<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv --> olmuş, basit z-skoru (0,398<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->) ile ayırt edilememiş ve 0,70<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H3 --> olan proje hedefi karşılanmamıştır. Aynı yöntemler 160<!-- kaynak: results/eld/tables/eld_data_report.csv --> müşterinin toplam yükünde (UCI ElectricityLoadDiagrams) değiştirilmeden uygulandığında tahmin hatası (MAPE* %3,24<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->) ve anomali olay F1 değeri (0,927<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv -->) belirgin biçimde iyileşmiştir. Gerçek etiketli bina verisinde (LEAD1.0) seçilen LightGBM modeli testte 0,899<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> ROC-AUC vermiş, ancak veri boşluğu ve donmuş sayaç dışındaki davranışsal anomalilerde PR-AUC 0,051<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> düzeyinde kalmıştır. Sonuçlar, tek hanede hem tahminin hem de anomali tespitinin toplulaştırılmış yüke göre çok daha zor olduğunu ve tek bir doğrulama kümesinin model ayrımında sınırlı kaldığını göstermektedir.

**Anahtar kelimeler:** elektrik talep tahmini, anomali tespiti, LSTM, Seq2Seq, sızıntısız değerlendirme

## Abstract

This study addresses two questions on electricity consumption together: how much will be consumed in the next 24 hours, and when observed consumption is anomalous. Minute-level measurements of a single household (UCI IHEPC) were aggregated to hourly resolution and split chronologically into training, validation and test sets. A weighted ensemble of a Seq2Seq-LSTM and an LSTM (F13-ens) was selected for forecasting using the validation set only, and the test set was used once. On the test set F13-ens reached a mean absolute error of 0.4062<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW and reduced the error by 26.0<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->% relative to the weekly seasonal naive method. For anomaly detection, a forecast-residual score normalized by hour and day (A3-s2s-norm) was selected and evaluated with controlled synthetic anomalies, since true labels are not available. Its test event F1 was 0.384<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->, indistinguishable from a simple z-score (0.398<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->), and the project target of 0.70<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H3 --> was not met. When the same methods were applied unchanged to the aggregate load of 160<!-- kaynak: results/eld/tables/eld_data_report.csv --> customers (UCI ElectricityLoadDiagrams), both the forecasting error (MAPE* 3.24<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->%) and the anomaly event F1 (0.927<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv -->) improved markedly. On real labelled building data (LEAD1.0), the selected LightGBM model achieved a test ROC-AUC of 0.899<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->, while the PR-AUC for behavioural anomalies (other than data gaps and frozen meters) stayed at 0.051<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->. The results show that both forecasting and anomaly detection are much harder for a single household than for aggregate load, and that a single validation set has limited power to separate models.

**Keywords:** electricity demand forecasting, anomaly detection, LSTM, Seq2Seq, leakage-free evaluation

## 1. Giriş

### 1.1 Problem ve motivasyon

Elektrik şebekelerinde arz ile talebin dengelenmesi, kısa vadeli tüketimin doğru tahmin edilmesine bağlıdır. Akıllı sayaçların yaygınlaşmasıyla tahminin hane ve bina düzeyine inmesi mümkün olmuş, ancak bu düzeyde tüketimin toplulaştırılmış yüke göre çok daha oynak olduğu bildirilmiştir [1], [2]. Aynı veri, olağandışı tüketimin (arıza, unutulan cihaz, sayaç hatası, kaçak) erken fark edilmesi için de kullanılabilir [3]. Bu çalışmada bu iki ihtiyaç tek bir veri hattında ele alınmıştır.

Çalışmanın iki temel sorusu şunlardır:

1. **Ne kadar tüketilecek?** Geçmiş tüketimden gelecek 24 saatin saatlik tüketimi tahmin edilmiştir.
2. **Ne olağandışı?** Gözlenen tüketimin, tahmin edilen ya da olağan davranıştan anlamlı biçimde sapıp sapmadığı belirlenmiştir.

İki soru birbirine bağlıdır: iyi bir tahmin modeli, gözlem ile tahmin arasındaki farkın (tahmin artığının) anomali skoru olarak kullanılmasına olanak verir. Bu bağ, final anomali yönteminin temelini oluşturmaktadır.

### 1.2 Kapsam ve veri setleri

Ana veri seti tek bir haneye ait UCI Individual Household Electric Power Consumption (IHEPC) verisidir [4]. Yöntemlerin toplulaştırma düzeyine duyarlılığını görmek için aynı yöntemler, ayarları değiştirilmeden, UCI ElectricityLoadDiagrams20112014 verisindeki 160<!-- kaynak: results/eld/tables/eld_data_report.csv --> müşterinin toplam yüküne uygulanmıştır [5]. Hane verisinde gerçek anomali etiketi bulunmadığı için anomali yöntemleri kontrollü sentetik anomalilerle değerlendirilmiştir. Gerçek etiketlerle sınama yapabilmek için elle etiketlenmiş bina anomalileri içeren LEAD1.0 veri seti ek doğrulama olarak projeye eklenmiştir [6].

### 1.3 Araştırma soruları, hipotezler ve hedefler

Proje planında tanımlanan araştırma soruları (AS) ve hipotezler (Hp) aşağıda verilmiştir; AS5, LEAD verisi eklenirken protokolde tanımlanmıştır. Hedeflerdeki sayılar **hedeftir**; gerçekleşip gerçekleşmedikleri Sonuçlar bölümünde ayrıca değerlendirilmiştir.

- **AS1.** Kapılı tekrarlayan ağlar (LSTM, GRU), hane düzeyi saatlik tüketimin 24 saatlik tahmininde mevsimsel naif ve klasik regresyon yöntemlerinden daha düşük hata üretir mi? **Hp1:** LSTM ve GRU, test RMSE'sinde haftalık mevsimsel naif yöntemden (Seasonal Naive 168) ve Ridge regresyondan daha düşük hata verir.
- **AS2.** LSTM ile GRU arasında doğruluk ve eğitim maliyeti bakımından anlamlı bir fark var mıdır? **Hp2:** GRU benzer doğruluğu daha az parametre ve daha kısa sürede sağlar.
- **AS3.** Yeniden yapılandırma tabanlı LSTM-Autoencoder ve tahmin artığı dedektörü, istatistiksel ve klasik makine öğrenmesi yöntemlerinden daha iyi anomali tespiti yapar mı? **Hp3:** Derin yöntemler, özellikle seviye kayması ve desen anomalilerinde z-skoru ve Isolation Forest'tan daha yüksek başarı verir.
- **AS4.** Hane düzeyinde seçilen tahmin ve anomali yöntemleri, toplulaştırılmış şebeke yükünde nasıl davranır? **Hp4:** Toplulaştırma bireysel dalgalanmaları azalttığı için aynı yöntemler şebeke düzeyinde, ölçekten bağımsız metriklerde (MAPE, R², olay F1) hane düzeyine göre daha yüksek başarı gösterir.
- **AS5 (LEAD).** Gerçek etiketli bina verisinde denetimli bir sinir ağı (GRU), basit kurallardan ve ağaç modelinden daha iyi midir; davranışsal anomaliler ne ölçüde yakalanabilir?

Öneri formundaki hedefler şunlardır: **H1** sızıntısız, testlerle doğrulanmış bir veri hattı; **H2** en iyi tahmin modelinin test RMSE'sinin haftalık mevsimsel naif yönteme göre en az %10<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H2 --> düşük olması; **H3** anomali tespitinde olay F1 ≥ 0,70<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H3 --> ve derin yöntemlerin PR-AUC'sinin referanslardan yüksek olması; **H4** hata analizi ve çalışan bir demo uygulaması.

### 1.4 Raporun düzeni

Bölüm 2'de ilgili literatür ve değerlendirme tuzakları özetlenmiştir. Bölüm 3'te veri setleri, keşifsel analiz bulguları ve bölme stratejileri verilmiştir. Bölüm 4'te ön işleme, sızıntı önlemleri, sinir ağı mimarileri ve diğer yöntemler; Bölüm 5'te deney düzeni ve metrikler anlatılmıştır. Bölüm 6'da sonuçlar, Bölüm 7'de tartışma, Bölüm 8'de sınırlılıklar ve plandan sapmalar, Bölüm 9'da sonuç ve gelecek çalışmalar yer almaktadır. Sistemin genel akışı Şekil 1'de gösterilmiştir.

![Şekil 1](figures/G01_sistem_akisi.png)

**Şekil 1.** Sistem akışı: üç veri seti için ortak yöntem hattı (ön işleme → bölme → model → çıktı).<!-- görsel: docs/rapor/figures/G01_sistem_akisi.png -->

## 2. Literatür Taraması

Literatür taraması ağırlıklı olarak 2022–2026 yayınlarına dayandırılmıştır. Daha eski kaynaklar yalnızca kullanılan yöntemlerin ya da veri setlerinin özgün kaynakları olarak anılmıştır. Literatürdeki sayısal sonuçlar farklı veri, çözünürlük, ufuk, bölme ve metriklerle elde edildiği için bu çalışmanın sonuçlarıyla doğrudan karşılaştırılmamıştır.

### 2.1 Kısa vadeli talep tahmini

Tekrarlayan sinir ağlarında uzun bağımlılıkların öğrenilmesi, LSTM'nin kapı yapısıyla mümkün hâle gelmiştir [7]. GRU ve kodlayıcı–çözücü (Seq2Seq) mimarisi daha sonra önerilmiş [8], GRU'nun LSTM ile benzer başarı verdiği gösterilmiştir [9]. Güncel yük tahmini çalışmalarında LSTM, GRU ve basit RNN karşılaştırılmış [10], Transformer tabanlı modeller [11], [12] ve ayrıştırma ile birleştirilmiş çift yönlü LSTM'ler [13] önerilmiştir. Kısa vadeli yük tahmini yöntemlerinin kapsamlı derlemeleri [14], [15] ve hane düzeyi tahmine özgü bir derleme [1] de bulunmaktadır. Kodlayıcı–çözücü yapılı CNN-LSTM mimarisinin yük verisinde kullanımına bir örnek [16]'da verilmiştir; bu çalışma uzun vadeli aylık tepe yükü tahmin ettiği için burada yalnızca mimari örneği olarak anılmıştır.

IHEPC verisi üzerinde de çok sayıda derin model önerilmiştir: CNN-LSTM [17], CNN ile otokodlayıcı-BiLSTM birleşimi [18], ConvLSTM [19], nedensel dolgulu evrişimli dikkat [20], CNN–Transformer [21] ve çok ölçekli PatchTST [22]. Bu çalışmaların önemli bir kısmı yalnızca bir adım ileri tahmin yapmakta ya da normalize ölçekte hata bildirmektedir; aynı veride bildirilen hatalar arasında büyük farklar bulunmaktadır [23]. Bu çalışmaya protokol bakımından en yakın çalışma, aynı veride gün öncesi tahmini kronolojik test kümesiyle değerlendiren çalışmadır [24]. LSTM ile çift yönlü LSTM arasındaki farkın istatistiksel testle sınanması [25], model farklarının yorumlanmasında örnek alınmıştır.

Ağaç tabanlı modeller güçlü referanslardır. XGBoost [26] ve LightGBM [27] yük tahmininde öznitelik seçimiyle birlikte [28], LSTM ile hibrit olarak [29] ve Shapley değerleriyle açıklanarak [30] kullanılmıştır. Uzun ufuklu tahminde çok basit doğrusal modellerin Transformer modelleriyle yarışabildiği gösterilmiştir [31]; bu bulgu, bu çalışmada Ridge ve XGBoost'un referans olarak tutulmasının gerekçelerinden biridir. Toplulaştırma düzeyinin tahmin başarısına etkisi 479<!-- kaynak: literatür değeri, Shaqour vd. 2022 (docs/rapor/literatur_ozetleri.md, YN23) --> konutluk bir veride beş düzeyde incelenmiş ve düşük toplulaştırmada hatanın belirgin biçimde arttığı bildirilmiştir [2].

### 2.2 Zaman serisi anomali tespiti

Zaman serisi anomali tespitindeki derin öğrenme yöntemleri, tahmin tabanlı ve yeniden yapılandırma tabanlı yaklaşımlar olarak sınıflandırılmaktadır [32]. Tahmin tabanlı yaklaşımda LSTM'nin tahmin hatası anomali skoru olarak kullanılmış [33], [34]; yeniden yapılandırma tabanlı yaklaşımda LSTM kodlayıcı–çözücü normal davranışı yeniden kurmayı öğrenmiştir [35]. LSTM-Autoencoder yakın zamanda iç ortam hava kalitesi gibi farklı alanlarda da uygulanmıştır [36]. Isolation Forest, normal örneklerin profilini çıkarmak yerine anomalileri yalıtarak çalışan klasik bir yöntemdir [37]; eksen paralel bölmeden kaynaklanan sınırlılıkları için derin bir uzantısı önerilmiştir [38]. Tahmin aralığının dışına çıkmaya dayalı anomali tespiti, IHEPC verisini de içeren bir çalışmada incelenmiştir [39]. Otokodlayıcı ile federe öğrenmeyi birleştiren bir çalışmada ise eşik, uç değer kuramına dayanan POT yöntemiyle belirlenmiştir [40].

### 2.3 Bina enerji anomali tespiti ve LEAD

Bina enerji yönetiminde yapay zekâ ve büyük veri analitiğinin kullanımı geniş biçimde derlenmiştir [3]. Bina enerji tüketiminde anomali tespiti için zaman serisini görüntüye dönüştüren derin yöntemler [41] ve kümelemeyi denetimli öğrenmeyle birleştiren yarı denetimli yöntemler [42] önerilmiştir. Bina enerji tüketimi anomali verilerinde hazır yöntemleri karşılaştıran bir çalışmada Bagging ve Boosting yöntemlerinin sinir ağlarından daha iyi sonuç verdiği bildirilmiştir [43]. Gerçek etiketli kıyas verisinin azlığı, LEAD1.0 veri setinin yayımlanmasıyla kısmen giderilmiştir: ASHRAE Great Energy Predictor III yarışmasının [44] ve Building Data Genome 2 verisinin [45] bir yıllık sayaç serileri elle etiketlenmiştir [6]. Aynı veriyle düzenlenen Kaggle yarışmasının [46] birinci çözümü ağaç tabanlı denetimli bir sınıflandırıcıdır ve görülmemiş binalarda 0,9866<!-- kaynak: docs/lead_sonuclar.md §5 (Fu vd. 2022 özeti: private leaderboard ROC-AUC) --> ROC-AUC bildirmiştir [47].

LEAD üzerinde yapılan güncel çalışmalarda öznitelik mühendisliği ile ağaç ve sinir ağı modellerinin topluluğu [48], binaları kümeleyerek ayrı modeller kurma [49], farklı denetimli sınıflandırıcıların karşılaştırılması [50], bina bağlamını kullanan Transformer [51], GAN-LSTM [52] ve zaman serisi temel modelleri ile büyük dil modelleri [53], [54] denenmiştir. Bu çalışmaların bölme yöntemi, nedensellik kısıtı ve metrikleri birbirinden farklıdır; [52] hakem sürecinden geçmemiş bir ön baskıdır. Model kararlarının açıklanmasında Shapley değerlerine dayanan SHAP yöntemi [55], [56] ve bina enerji yönetiminde yorumlanabilir makine öğrenmesi derlemesi [57] yol gösterici olmuştur.

### 2.4 Değerlendirme yöntemleri ve tuzaklar

Tahmin değerlendirmesinde sık yapılan hatalar arasında uygunsuz bölme, normalize ölçekte hata bildirme ve naif referans yöntemin kullanılmaması sayılmaktadır [58], [59]. Zaman serisinde çapraz doğrulamanın geçerliliği koşula bağlıdır [60]; bu nedenle bu çalışmada kronolojik bölme ve test kümesinin tek kullanımı esas alınmıştır. Sıfıra yakın gerçek değerlerde MAPE'nin bozulduğu bilinmektedir [61]. Anomali tespitinde yaygın "point adjustment" değerlendirmesinin performansı abarttığı ve rastgele bir skoru bile iyi gösterebildiği gösterilmiştir [62]. Yaygın kıyas veri setlerindeki anomalilerin önemli bir kısmının çok basit kurallarla bulunabildiği ve bunun ilerleme yanılsaması yarattığı da savunulmuştur [63], [64]. Aralık biçimindeki anomaliler için eşikten bağımsız yeni ölçüler önerilmiş [65] ve anomali tespit algoritmaları geniş bir kıyas üzerinde sistematik olarak karşılaştırılmıştır [66].

### 2.5 Literatürdeki boşluk ve çalışmanın konumu

Tablo 1'de literatürde sık görülen eksiklikler ve bu çalışmada bunlara karşı alınan önlemler özetlenmiştir. Burada "ilk kez" türünden bir iddiada bulunulmamış; katkı, bilinen yöntemlerin sızıntısız ve tekrarlanabilir bir protokolle tek veri hattında birleştirilmesi ve sınırlarının açıkça raporlanması olarak tanımlanmıştır.

**Tablo 1.** Literatürde sık görülen eksiklikler ve bu çalışmadaki karşılıkları.

| Literatürde sık görülen durum | Bu çalışmada yapılan |
|---|---|
| Yalnız bir adım (1 saat) ileri tahmin | 24 saatlik doğrudan çok çıktılı tahmin; ayrıca 1 saat ve günlük toplam düzeyleri |
| Naif referans yöntemin raporlanmaması | Persistence, Seasonal Naive 24 ve 168; her modelin Seasonal Naive 168'e göre kazancı |
| k-katlı çapraz doğrulama, test kümesinin tekrar kullanımı | Kronolojik bölme; hiperparametre araması eğitim içi zamansal katlarda; test bir kez |
| Normalize ölçekte hata | Bütün metrikler ters ölçekleme sonrası kW'ta; MAPE yalnız sıfırdan uzak değerlerde |
| Tek seed, belirsizlik yok | Final modellerde üç seed, ortalama ± standart sapma |
| Kolay sentetik anomali, eşiğin testte seçilmesi | Dört anomali türü, oynaklığa göre ölçekli büyüklük, eşik yalnız doğrulamada; point adjustment yok |
| Gerçek etiketli değerlendirme eksikliği | LEAD1.0 ile gerçek etiketlerde, alt türlere ayrılmış değerlendirme |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

## 3. Veri Setleri

### 3.1 Hane verisi (UCI IHEPC)

IHEPC verisi Fransa'da tek bir hanenin Aralık 2006 – Kasım 2010 arasındaki dakikalık ölçümlerini içermektedir [4]. Ham veri 2.075.259<!-- kaynak: data/raw/household_power_consumption.txt (betikle sayıldı) --> satırdan oluşmakta, dakikaların %1,25'i<!-- kaynak: data/raw/household_power_consumption.txt (betikle sayıldı); tam dakika ızgarasına göre --> eksik bulunmaktadır. Ölçümler saatlik çözünürlüğe indirgendiğinde 34.589<!-- kaynak: data/processed/hourly.parquet (betikle sayıldı) --> saat elde edilmiş, bunların 432'si<!-- kaynak: data/processed/hourly.parquet (betikle sayıldı) --> eksik veri nedeniyle doldurulmuştur (doldurma kuralı Bölüm 4.1'de anlatılmıştır). Veri setlerinin genel özellikleri Tablo 2'de verilmiştir.

**Tablo 2.** Kullanılan üç veri setinin özeti.

| Veri seti | Birim | Saat / satır | Dönem | Doldurulan saat | Etiket |
|---|---|---|---|---|---|
| Hane (UCI IHEPC) | tek hane | 34589 | 2006-12-16 – 2010-11-26 | 432 | yok (sentetik enjeksiyon) |
| Şebeke (UCI ELD) | 160 / 370 müşteri | 26304 | 2012-01-01 – 2014-12-31 | 12 | yok (sentetik enjeksiyon) |
| LEAD1.0 | 200 bina | 1641841 | 2016-01-01 – 2016-12-31 | doldurulmaz | gerçek; anomali oranı 0,0227 |
<!-- kaynak: docs/rapor/tables/T01_veri_setleri.md -->

Keşifsel analiz yalnız eğitim döneminde yapılmıştır; böylece test kümesinin hiçbir karara etkisi olmamıştır. Şekil 2'de görüldüğü gibi tüketim belirgin bir günlük ve haftalık örüntü taşımaktadır: hafta içinde sabah ve akşam tepeleri, hafta sonunda ise gün boyu daha yüksek bir düzey görülmektedir. Doldurulmamış saatlerde ortalama tüketim hafta içinde 1,021<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı), doldurulmamış saatler --> kW, hafta sonunda 1,251<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı), doldurulmamış saatler --> kW'tır. Otokorelasyon 24 saatlik gecikmede 0,432<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı), statsmodels acf -->, 168 saatlik gecikmede 0,455<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı), statsmodels acf --> değerini almaktadır; bu tepeler günlük ve haftalık döngüleri doğrulamakta ve Seasonal Naive 24 ile 168 referanslarının gerekçesini oluşturmaktadır. Alt sayaçlar toplam aktif enerjinin ancak bir bölümünü ölçmektedir: eğitim döneminde enerjinin %52,5'i<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı), alt sayaç enerji payı --> hiçbir alt sayaçla ölçülmemiş, alt sayaç 3'ün (su ısıtıcı ve klima) payı %33,6<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı), alt sayaç enerji payı -->, alt sayaç 1 ve 2'nin payları sırasıyla %6,3<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı), alt sayaç enerji payı --> ve %7,6<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı), alt sayaç enerji payı --> olmuştur. Toplam güç ile akım arasındaki korelasyon 0,9995<!-- kaynak: data/processed/hourly.parquet, yalnız train (betikle hesaplandı) --> olduğundan akım, hedefle neredeyse aynı bilgiyi taşıdığı için öznitelik olarak kullanılmamıştır.

![Şekil 2](figures/G07_hane_oruntu.png)

**Şekil 2.** Hane tüketiminin günlük ve haftalık örüntüsü (yalnız eğitim dönemi): (a) saat × haftanın günü ortalaması, (b) hafta içi ve hafta sonu günlük profili.<!-- görsel: docs/rapor/figures/G07_hane_oruntu.png -->

### 3.2 Şebeke verisi (UCI ElectricityLoadDiagrams20112014)

Şebeke verisi Portekiz'de 370<!-- kaynak: results/eld/tables/eld_data_report.csv --> müşterinin 15 dakikalık tüketimini içermektedir [5]. Bazı müşterilerin ölçümleri dönemin ortasında başladığı için başlangıç öncesi sıfır değerleri toplama katılmasın diye, 2012 başında aktif olan 160<!-- kaynak: results/eld/tables/eld_data_report.csv --> müşterinin toplamı saatlik şebeke yükü olarak kullanılmıştır. Yaz saati geçişlerinden kaynaklanan 6<!-- kaynak: results/eld/tables/eld_dst_fixes.csv --> günlük kayma düzeltilmiş, sonuçta 26.304<!-- kaynak: results/eld/tables/eld_data_report.csv --> saatlik bir seri elde edilmiş ve bunun 12<!-- kaynak: results/eld/tables/eld_data_report.csv --> saati doldurulmuştur. Ortalama toplam yük 106,0<!-- kaynak: results/eld/tables/eld_data_report.csv (kW → MW) --> MW'tır. Şekil 3'te hane ve şebeke serilerinden birer hafta yan yana gösterilmiştir; şebeke yükünün günlük deseni hane tüketimine göre çok daha düzenlidir.

![Şekil 3](figures/G08_ornek_seriler.png)

**Şekil 3.** Üç veri setinden örnek seriler: (a) hane, bir hafta (eğitim), (b) şebeke, bir hafta (eğitim), (c) LEAD, medyan tüketime en yakın bina, 2016; etiketli saatler alt türe göre renkli.<!-- görsel: docs/rapor/figures/G08_ornek_seriler.png -->

### 3.3 Gerçek etiketli bina verisi (LEAD1.0)

LEAD1.0, ASHRAE Great Energy Predictor III verisinden türetilmiş ve ticari binaların saatlik elektrik sayaç okumalarına elle anomali etiketi konmuş bir veri setidir [6], [44], [45]. Bu çalışmada Kaggle yarışmasının etiketli eğitim dosyası kullanılmıştır [46]. Ham 1.749.494<!-- kaynak: results/lead/tables/dataset_summary.csv --> satırdan yalnızca tüketim değeri eksik olan satırlar çıkarılmış ve 200<!-- kaynak: results/lead/tables/dataset_summary.csv --> binaya ait 1.641.841<!-- kaynak: results/lead/tables/dataset_summary.csv --> satır kalmıştır; eksik saatler doldurulmamış, zaman ızgarasında boşluk olarak bırakılmıştır. Saatlerin %2,27'si<!-- kaynak: results/lead/tables/dataset_summary.csv --> anomali olarak etiketlidir; 5.811<!-- kaynak: results/lead/tables/dataset_summary.csv --> anomali olayının %47,8'i<!-- kaynak: results/lead/tables/dataset_summary.csv --> tek saatliktir. Binalar 14<!-- kaynak: data/raw/lead/building_sites.csv (--stage sites çıktısı) --> farklı siteye dağılmaktadır.

Etiketlerin önemli bir kısmının veri kalitesi olaylarına karşılık geldiği görülmüştür. Bu nedenle her anomali saati değerlendirme amacıyla üç alt türe ayrılmıştır: bir önceki veya sonraki saati eksik olan **boşluk kenarı** (gap_edge), en az üç saat aynı değerde kalan **donmuş okuma** (frozen) ve geri kalan **davranışsal** anomaliler (other). Anomali saatlerinin %12,3'ü<!-- kaynak: data/processed/lead_clean.parquet + src/datasets/lead/features.evaluation_labels (betikle), anomali saatleri içinde pay --> boşluk kenarı, %62,2'si<!-- kaynak: data/processed/lead_clean.parquet + src/datasets/lead/features.evaluation_labels (betikle), anomali saatleri içinde pay --> donmuş okuma ve %25,5'i<!-- kaynak: data/processed/lead_clean.parquet + src/datasets/lead/features.evaluation_labels (betikle), anomali saatleri içinde pay --> davranışsaldır. Alt tür etiketleri yalnızca değerlendirmede kullanılmış, hiçbir modele girdi olarak verilmemiştir. Şekil 4'te her alt türden birer örnek gösterilmiştir. Projenin konusu olağandışı tüketim davranışı olduğu için LEAD'de birincil metrik, davranışsal alt türdeki PR-AUC olarak belirlenmiştir.

![Şekil 4](figures/G17_lead_alt_tur_ornekleri.png)

**Şekil 4.** LEAD gerçek etiketlerinin üç alt türünden birer örnek olay (çizgideki kesikler eksik saatlerdir).<!-- görsel: docs/rapor/figures/G17_lead_alt_tur_ornekleri.png -->

### 3.4 Bölme stratejileri

Hane ve şebeke verileri **kronolojik** olarak bölünmüş, rastgele karıştırma yapılmamıştır (Şekil 5). Hane verisinde doğrulama dönemi ikiye ayrılmıştır: yöntem, pencere ve eşik seçimleri yalnız ilk yarıda (val-dev) yapılmış, ikinci yarı (val-hold) seçimden bağımsız bir ölçüm için ayrılmıştır. Test dönemi her veri setinde yalnızca bir kez, bütün seçimler sabitlendikten sonra kullanılmıştır. Değerlendirmede hedef penceresinde doldurulmuş saat bulunan pencereler çıkarılmış; sonuçta doğrulamada 4.213<!-- kaynak: docs/rapor/tables/T02_bolme.csv -->, testte 5.481<!-- kaynak: docs/rapor/tables/T02_bolme.csv --> pencere değerlendirilmiştir. Tarihler ve örnek sayıları Tablo 3'te verilmiştir.

![Şekil 5](figures/G09_bolme_zaman_cizelgesi.png)

**Şekil 5.** Hane ve şebeke verisinin kronolojik bölme çizelgesi.<!-- görsel: docs/rapor/figures/G09_bolme_zaman_cizelgesi.png -->

**Tablo 3.** Kronolojik bölme: tarihler ve örnek sayıları.

| Veri | Küme | Başlangıç | Bitiş | Saat | Doldurulan saat | Değerlendirilen pencere |
|---|---|---|---|---|---|---|
| Hane | Eğitim | 2006-12-16 | 2009-09-30 | 24463 | 138 |  |
| Hane | val-dev | 2009-10-01 | 2009-12-31 | 2208 | 0 | 4213 (val-dev + val-hold) |
| Hane | val-hold | 2010-01-01 | 2010-03-31 | 2160 | 86 |  |
| Hane | Test | 2010-04-01 | 2010-11-26 | 5758 | 208 | 5481 |
| Şebeke | Eğitim | 2012-01-01 | 2013-12-31 | 17544 | 8 |  |
| Şebeke | Doğrulama | 2014-01-01 | 2014-06-30 | 4344 | 2 |  |
| Şebeke | Test | 2014-07-01 | 2014-12-31 | 4416 | 2 | 4368 |
<!-- kaynak: docs/rapor/tables/T02_bolme.md -->

LEAD verisinde amaç görülmemiş binalara genellemeyi ölçmek olduğu için bölme **bina bazında** yapılmıştır: her tekrarda binalar 120<!-- kaynak: results/lead/tables/splits.csv (bina bölmesi, seed 42; parça başına bina sayısı betikle sayıldı) --> eğitim, 40<!-- kaynak: results/lead/tables/splits.csv (bina bölmesi, seed 42; parça başına bina sayısı betikle sayıldı) --> doğrulama ve 40<!-- kaynak: results/lead/tables/splits.csv (bina bölmesi, seed 42; parça başına bina sayısı betikle sayıldı) --> test binası olarak ayrılmış, aynı bina iki parçada bulunmamıştır. Sonuçların bölmeye duyarlılığını görmek için bu işlem üç farklı seed ile tekrarlanmıştır (Şekil 6).

![Şekil 6](figures/G10_lead_bina_bolmesi.png)

**Şekil 6.** LEAD bina bölmesi: üç seed için her binanın ait olduğu parça.<!-- görsel: docs/rapor/figures/G10_lead_bina_bolmesi.png -->

### 3.5 Veri setlerinin sınırlılıkları

Hane verisi tek bir haneye aittir; sonuçların başka hanelere genellenebilirliği sınırlıdır ve veride gerçek anomali etiketi yoktur. Hane test dönemi ağırlıklı olarak ilkbahar ve yaz aylarını kapsarken doğrulama dönemi sonbahar ve kışa denk gelmektedir; bu mevsim farkı sonuçların yorumunda dikkate alınmıştır. Şebeke verisinde müşteri türleri veri açıklamasında verilmemiştir. LEAD verisi yalnızca bir yılı ve ticari binaları kapsamaktadır; etiketlerin bir kısmı veri kalitesi olaylarını yansıtmakta ve bazı belirgin tepeler etiketsiz kalmaktadır.

## 4. Yöntem

### 4.1 Ön işleme ve öznitelikler

Hane verisinde dakikalık ölçümler saatlik ortalamaya indirgenmiştir; güç değerlerinin saatlik ortalaması kW cinsinden saatlik enerjiye (kWh) eşittir. Bir saatteki dakikaların %50'den<!-- kaynak: configs/config.yaml preprocess --> fazlası eksikse o saat eksik sayılmıştır. En çok 3<!-- kaynak: configs/config.yaml preprocess.interp_max_gap_hours --> saatlik boşluklar iki yandaki gözlemler arasında doğrusal interpolasyonla, daha uzun boşluklar 168<!-- kaynak: configs/config.yaml preprocess.long_gap_fill_lag_hours --> saat (bir hafta) önceki aynı saatin değeriyle doldurulmuş ve bu saatler `is_imputed` bayrağıyla işaretlenmiştir. Kısa boşluk interpolasyonu boşluğun sonraki gözlemini kullandığından tümüyle nedensel değildir; bu nedenle interpolasyon her küme içinde ayrı uygulanmış, küme sınırlarına yakın boşluklar yalnız geçmişe bakan hafta-önce yöntemiyle doldurulmuştur. Doldurulmuş saat içeren hedef pencereleri eğitimde kullanılmış, ancak değerlendirme metriklerinden çıkarılmıştır.

Takvim bilgisi 8<!-- kaynak: configs/config.yaml features.calendar --> öznitelikle verilmiştir: saat, haftanın günü ve ay için sinüs–kosinüs kodlaması ile hafta sonu ve Fransa resmî tatil bayrakları. Üç öznitelik seti tanımlanmıştır: **A** yalnız hedef (toplam aktif güç), **B** hedef ve takvim, **C** ise B'ye ek olarak 6<!-- kaynak: configs/config.yaml features.extra --> ölçüm sütunu (üç alt sayaç, alt sayaçlarca ölçülmeyen enerji, gerilim ve reaktif güç). Akım, Bölüm 3.1'de belirtildiği gibi hedefle neredeyse aynı bilgiyi taşıdığından hiçbir sette kullanılmamıştır. Hava durumu öznitelikleriyle yapılan ek deneme Bölüm 8'de ele alınmıştır. Bütün sürekli öznitelikler `StandardScaler` ile ölçeklenmiş; ölçekleyici yalnız eğitim kümesine uydurulmuş, ölçek istatistikleri her modelin kayıt dosyasına (checkpoint) yazılmıştır. Modeller ölçekli hedefle eğitilmiş, bütün metrikler ters ölçekleme sonrası kW cinsinden hesaplanmıştır.

Tahmin pencereleri birer saat kaydırılarak oluşturulmuştur: girdi, t'den önceki L saatin öznitelikleri; hedef, t'den başlayan 24<!-- kaynak: models/F4-torch-128x64-fut_best.pt (forecast.horizon) --> saatin tüketimidir. Proje planında L = 168<!-- kaynak: configs/config.yaml forecast.lookback (plan değeri) --> öngörülmüş, doğrulama kümesindeki pencere uzunluğu karşılaştırmasından sonra final modellerde L = 48<!-- kaynak: models/F10-opt_best.pt (forecast.lookback) --> kullanılmıştır (Bölüm 4.8). Şebeke verisinde aynı adımlar uygulanmış, yalnız tatil takvimi Portekiz'e göre alınmıştır. LEAD verisinde tüketim `log1p` ile dönüştürülmüş, eksik saatler doldurulmamış ve ölçekleyiciler yalnız eğitim binalarına uydurulmuştur.

### 4.2 Veri sızıntısına karşı önlemler

Zaman serisinde geleceğe ait bilginin eğitime ya da seçime karışması sonuçları sistematik olarak iyimser gösterir [58], [60]. Bu nedenle aşağıdaki önlemler alınmış ve çoğu birim testiyle (pytest) güvenceye bağlanmıştır:

- Bütün bölmeler kronolojiktir (LEAD'de bina bazında); kümelerin zaman aralıkları ya da bina listeleri kesişmez.
- Ölçekleyiciler, Isolation Forest, otokodlayıcı ve tahmin modelleri yalnız eğitim verisiyle uydurulmuştur; doğrulama ve teste yalnız dönüşüm uygulanmıştır.
- Bir pencerenin girdisi önceki kümenin son saatlerini kullanabilir (geçmiş bilgi), ancak hedefi küme sınırını aşamaz.
- Sentetik anomaliler ham kW değerlerine, verinin ayrı kopyalarında eklenmiş; özgün veri değiştirilmemiştir.
- Merkezli hareketli ortalama, geriye doğru doldurma ve geleceğe bakan öznitelik kullanılmamıştır. LEAD'de yalnız döngüsel takvim kullanılmış, mutlak tarih (yılın günü, zaman damgası) bir testle yasaklanmıştır. Tek yıllık veride mutlak tarih, birçok binada aynı saatte başlayan veri olaylarının ezberlenmesine izin verebileceği için bu kısıt konmuştur.
- Literatür kıyası için geleceğe bakan özniteliklerle kurulan tek LEAD satırı (L1-OFF) ayrı bir sütun listesinde tutulmuş, hiçbir nedensel modele girmediği testle denetlenmiş ve seçime katılmamıştır.

Önceden bilinen ve kabul edilen iki sınır vardır. Birincisi, kısa boşluk interpolasyonunun sonraki gözlemi kullanmasıdır; etkisi birkaç doldurulmuş girdi saatiyle sınırlıdır ve doldurulmuş hedefler zaten değerlendirme dışındadır. İkincisi, hane tahmin modellerinin ve LSTM-Autoencoder'ın erken durdurmasında doğrulama kümesinin tamamının kullanılmasıdır; ağırlıklar doğrulama verisiyle güncellenmemiş, ancak epoch seçimi bu veriye bağlı kalmıştır. Bu nedenle val-hold dönemi bu modeller için tam bağımsız değildir; test kümesi bu sorunu taşımamaktadır.

### 4.3 Sinir ağı mimarileri

Tahmin modellerinin temelinde kapılı tekrarlayan ağlar bulunmaktadır. LSTM hücresi her adımda unutma, giriş ve çıkış kapılarıyla hücre durumunu günceller: fₜ = σ(W_f[hₜ₋₁, xₜ] + b_f), iₜ = σ(W_i[hₜ₋₁, xₜ] + b_i), oₜ = σ(W_o[hₜ₋₁, xₜ] + b_o), cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ tanh(W_c[hₜ₋₁, xₜ] + b_c), hₜ = oₜ ⊙ tanh(cₜ) [7]. GRU, ayrı bir hücre durumu tutmadan güncelleme (zₜ) ve sıfırlama (rₜ) kapılarıyla gizli durumu doğrudan günceller: hₜ = (1 − zₜ) ⊙ hₜ₋₁ + zₜ ⊙ tanh(W[rₜ ⊙ hₜ₋₁, xₜ]). Kapı sayısı daha az olduğundan aynı gizli boyutta daha az parametre içerir [8], [9]. Aşağıda B yığın (batch) boyutunu göstermektedir. Kullanılan hiperparametreler Tablo 4'te verilmiştir.

**Seq2Seq-LSTM (F10-opt).** Kodlayıcı–çözücü yapısı [8], 24 saatlik çıktının her saatini ayrı bir çözücü adımında üretmek için seçilmiştir; benzer bir kodlayıcı–çözücü yapısı yük verisinde de kullanılmıştır [16]. Kodlayıcı LSTM, [B, 48<!-- kaynak: models/F10-opt_best.pt (forecast.lookback) -->, 9<!-- kaynak: models/F10-opt_best.pt (features) -->] boyutlu geçmiş penceresini (tüketim ve 8<!-- kaynak: configs/config.yaml features.calendar --> takvim özniteliği) okur ve her biri [1<!-- kaynak: models/F10-opt_best.pt (forecast.layers) -->, B, 128<!-- kaynak: models/F10-opt_best.pt (forecast.hidden) -->] boyutundaki son (h, c) durumunu çözücüye aktarır. Çözücü LSTM, her hedef saat için yalnızca o saatin önceden bilinen takvimini alır ([B, 24<!-- kaynak: models/F4-torch-128x64-fut_best.pt (forecast.horizon) -->, 8<!-- kaynak: configs/config.yaml features.calendar -->]). Çözücü kendi önceki tahminini ya da gerçek hedefi girdi olarak almadığı için öğretmen zorlaması (teacher forcing) ve adım adım hata birikimi yoktur. Çözücünün [B, 24<!-- kaynak: models/F4-torch-128x64-fut_best.pt (forecast.horizon) -->, 128<!-- kaynak: models/F10-opt_best.pt (forecast.hidden) -->] boyutlu çıktısı her adımda doğrusal bir katmanla tek değere indirilir ve [B, 24<!-- kaynak: models/F4-torch-128x64-fut_best.pt (forecast.horizon) -->] boyutlu tahmin elde edilir. Model 141.953<!-- kaynak: models/F10-opt_best.pt (state_dict parametre sayısı, betikle) --> parametre içermektedir (Şekil 7).

![Şekil 7](figures/G02_mimari_seq2seq.png)

**Şekil 7.** Seq2Seq-LSTM (F10-opt) mimarisi ve tensör boyutları.<!-- görsel: docs/rapor/figures/G02_mimari_seq2seq.png -->

**LSTM (F5-opt).** Aynı [B, 48<!-- kaynak: models/F5-opt_best.pt (forecast.lookback) -->, 9<!-- kaynak: models/F5-opt_best.pt (features) -->] girdisi 2<!-- kaynak: models/F5-opt_best.pt (forecast.layers) --> katmanlı, 128<!-- kaynak: models/F5-opt_best.pt (forecast.hidden) --> gizli birimli bir LSTM'den geçirilir. Son katmanın son gizli durumu ([B, 128<!-- kaynak: models/F5-opt_best.pt (forecast.hidden) -->]) tek bir doğrusal katmanla doğrudan [B, 24<!-- kaynak: models/F4-torch-128x64-fut_best.pt (forecast.horizon) -->] boyutlu tahmine dönüştürülür. Bu doğrudan çok çıktılı yapı kodlayıcı–çözücüden daha basittir ve gelecek saatlerin takvimini kullanmaz. Model 206.360<!-- kaynak: models/F5-opt_best.pt (state_dict parametre sayısı, betikle) --> parametre içermektedir (Şekil 8).

![Şekil 8](figures/G03_mimari_lstm.png)

**Şekil 8.** LSTM (F5-opt) mimarisi ve tensör boyutları.<!-- görsel: docs/rapor/figures/G03_mimari_lstm.png -->

**GRU.** Hane tahmininde GRU (F6-C), LSTM ile aynı doğrudan çıktı başlığıyla kurulmuştur. Doğrulamada en iyi sonucu C öznitelik setiyle ve 168<!-- kaynak: models/F6-C_best.pt (forecast.lookback) --> saatlik pencereyle verdiği için girdisi [B, 168<!-- kaynak: models/F6-C_best.pt (forecast.lookback) -->, 15<!-- kaynak: models/F6-C_best.pt (features) -->] boyutundadır; 2<!-- kaynak: models/F6-C_best.pt (forecast.layers) --> katman ve 64<!-- kaynak: models/F6-C_best.pt (forecast.hidden) --> gizli birimle 42.072<!-- kaynak: models/F6-C_best.pt (state_dict parametre sayısı, betikle) --> parametre içerir. LEAD'deki ana sinir ağı L2 de bir GRU sınıflandırıcıdır. Son 48<!-- kaynak: configs/lead.yaml deep.window --> saatin log ölçekli okuması, takvim ve (full sette) eksiklik maskesi kanalları [B, 48<!-- kaynak: configs/lead.yaml deep.window -->, C] boyutunda girer. Model, binalar arası ölçek farkını azaltmak için okumanın pencere medyanından farkını ek bir kanal olarak kendisi hesaplar ([B, 48<!-- kaynak: configs/lead.yaml deep.window -->, C + 1]); bu medyan yalnız penceredeki geçmiş saatlerden alınır. GRU'nun son gizli durumu dropout ve doğrusal katmandan geçirilerek t saatinin anomali logiti ([B]) üretilir. Sınıf dengesizliği nedeniyle kayıp, pozitif ağırlığı eğitimdeki negatif/pozitif oranına eşit olan ağırlıklı ikili çapraz entropidir (Şekil 9).

![Şekil 9](figures/G04_mimari_gru.png)

**Şekil 9.** GRU mimarileri: (a) hane tahmini (F6-C), (b) LEAD L2 sınıflandırıcısı.<!-- görsel: docs/rapor/figures/G04_mimari_gru.png -->

**LSTM-Autoencoder (A2).** Yeniden yapılandırma tabanlı anomali tespiti için LSTM kodlayıcı–çözücü [35] kullanılmıştır. Girdi, yalnız hedeften oluşan 24<!-- kaynak: configs/config.yaml anomaly.ae.window --> saatlik pencerelerdir ([B, 24<!-- kaynak: configs/config.yaml anomaly.ae.window -->, 1]). Kodlayıcıda ilk LSTM katmanı [B, 24<!-- kaynak: configs/config.yaml anomaly.ae.window -->, 64<!-- kaynak: configs/config.yaml anomaly.ae.hidden -->] dizisini, ikinci katman [B, 32<!-- kaynak: configs/config.yaml anomaly.ae.latent -->] boyutlu gizil vektörü üretir. Bu vektör her zaman adımına kopyalanarak ([B, 24<!-- kaynak: configs/config.yaml anomaly.ae.window -->, 32<!-- kaynak: configs/config.yaml anomaly.ae.latent -->]) simetrik iki katmanlı çözücüye verilir ve doğrusal katmanla [B, 24<!-- kaynak: configs/config.yaml anomaly.ae.window -->, 1] boyutlu yeniden yapılandırma elde edilir. Dar boğaz nedeniyle model olağan günlük deseni öğrenir; olağandışı pencereler iyi kurulamaz. Bir saat 24<!-- kaynak: configs/config.yaml anomaly.ae.window --> farklı pencerede yer aldığından, o saatin skoru bu pencerelerdeki karesel hatalarının ortalamasıdır. Bu pencerelerin bir kısmı o saatten sonraki saatleri de içerdiği için A2'nin skoru tümüyle nedensel değildir; A2 bu nedenle çevrimdışı bir karşılaştırma yöntemi olarak yorumlanmıştır. Model 63.297<!-- kaynak: models/A2_best.pt (state_dict parametre sayısı, betikle) --> parametre içerir ve yalnız eğitim kümesinde eğitilmiştir (Şekil 10). Eğitim verisinde gerçek anomaliler bulunabileceği (kontaminasyon) bir sınırlılıktır.

![Şekil 10](figures/G05_mimari_lstm_ae.png)

**Şekil 10.** LSTM-Autoencoder (A2) mimarisi ve yeniden yapılandırma skoru.<!-- görsel: docs/rapor/figures/G05_mimari_lstm_ae.png -->

**Diğer sinir ağları.** Daha basit bir sinir ağı referansı olarak çok katmanlı algılayıcı (MLP, F4) kullanılmıştır. Pencere düzleştirilerek iki gizli katmanlı ağa verilmiş, her hedef saatin önceden bilinen bilgileri (takvim ve bir hafta önceki değer) girdiye eklenmiştir (231.128<!-- kaynak: models/F4-torch-128x64-fut_best.pt (state_dict parametre sayısı, betikle) --> parametre). CNN-LSTM (F11) ise 32<!-- kaynak: configs/config.yaml forecast.cnn.channels --> kanallı bir evrişim, ReLU ve maksimum havuzlama katmanından sonra bir LSTM ve doğrusal çıktı katmanı içerir; IHEPC üzerinde önerilen CNN-LSTM yapılarıyla [17] karşılaştırma için eklenmiştir.

**Tablo 4.** Sinir ağı modellerinin hiperparametreleri (checkpoint ve yapılandırma dosyalarından).

| Model | Mimari | Girdi | Ufuk | Gizli × katman | Dropout | lr | Weight decay | Batch | Kayıp | Karıştırma |
|---|---|---|---|---|---|---|---|---|---|---|
| F10-opt | seq2seq | 48 × 9 | 24 | 128 × 1 | 0,355 | 0,00178 | 0,0000566 | 64 | l1 | True |
| F5-opt | lstm | 48 × 9 | 24 | 128 × 2 | 0,341 | 0,000648 | 0,0000518 | 64 | huber | False |
| F6-C | gru | 168 × 15 | 24 | 64 × 2 | 0,200 | 0,00100 | 0,0000100 | 64 | mse | False |
| A2 LSTM-AE | lstm-ae | 24 × 1 | – | 64 → 32 | 0,100 | 0,00100 | 0,000 | 128 | mse | – |
| LEAD L2 (3 seed) | gru-sınıflandırıcı | 48 × C | – | 128 × 1 / 64 × 2 | 0,078–0,180 | 0,00138–0,00292 | 0,0000100 | 512 | ağırlıklı BCE | – |
<!-- kaynak: docs/rapor/tables/T03_hiperparametreler.md -->

Hane tahmin modelleri açık yazılmış aynı eğitim döngüsüyle eğitilmiştir: Adam eniyileyicisi [67], en çok 60<!-- kaynak: configs/config.yaml forecast.max_epochs --> epoch, doğrulama MAE'sine (kW) göre 8<!-- kaynak: configs/config.yaml forecast.early_stopping_patience --> epoch sabırlı erken durdurma, `ReduceLROnPlateau` (çarpan 0,5<!-- kaynak: configs/config.yaml forecast.scheduler_factor -->, sabır 3<!-- kaynak: configs/config.yaml forecast.scheduler_patience -->) ve normu 1,0<!-- kaynak: configs/config.yaml forecast.grad_clip --> ile sınırlanan gradyan kırpma. En düşük doğrulama MAE'sine sahip epoch'un ağırlıkları kaydedilmiştir. A2 LSTM-Autoencoder aynı döngü ayarlarıyla (en çok 60<!-- kaynak: configs/config.yaml anomaly.ae.max_epochs --> epoch, sabır 8<!-- kaynak: configs/config.yaml anomaly.ae.early_stopping_patience -->) eğitilmiş, ancak erken durdurma ve model seçimi doğrulama kümesindeki yeniden yapılandırma kaybına (MSE) göre yapılmıştır. LEAD GRU sınıflandırıcıları (L2, L2-FE) ise ağırlıklı ikili çapraz entropiyle, sabit 0,00001<!-- kaynak: src/pipelines/lead_models.py train_classifier (Adam weight_decay, sabit; betikle okundu) --> weight decay'li Adam ve normu 1,0<!-- kaynak: configs/lead.yaml deep.grad_clip --> ile sınırlanan gradyan kırpmayla en çok 40<!-- kaynak: configs/lead.yaml deep.max_epochs --> epoch eğitilmiş, öğrenme oranı zamanlayıcısı kullanılmamıştır. Erken durdurma (8<!-- kaynak: configs/lead.yaml deep.patience --> epoch sabır) doğrulama binalarında L2'de genel PR-AUC'ye, L2-FE'de genel ve `other` PR-AUC'nin ortalamasına göre yapılmıştır.

### 4.4 Referans ve klasik tahmin modelleri

Sinir ağlarının katkısını ölçmek için üç naif referans kullanılmıştır: Persistence (son gözlenen değer bütün ufuk boyunca tekrarlanır), Seasonal Naive 24 (dünün aynı saati) ve Seasonal Naive 168 (geçen haftanın aynı saati). Klasik makine öğrenmesi referansı Ridge regresyondur (F3-cal); hedefin 26<!-- kaynak: configs/config.yaml forecast.ridge.lags --> gecikmesi ve son girdi saatinin takvimiyle 24<!-- kaynak: models/F4-torch-128x64-fut_best.pt (forecast.horizon) --> çıktılı doğrusal bir modeldir. Güçlü bir ağaç tabanlı referans olarak XGBoost [26] aynı tablo yapısına 27<!-- kaynak: configs/config.yaml forecast.xgboost.lags --> gecikmeyle uygulanmış (F12-L336) ve ağaç sayısı en çok 1.000<!-- kaynak: configs/config.yaml forecast.xgboost.n_estimators --> olacak biçimde doğrulama MAE'siyle erken durdurulmuştur.

Final tahmin modeli F13-ens, Seq2Seq-LSTM ile LSTM tahminlerinin ağırlıklı ortalamasıdır: ŷ = 0,8<!-- kaynak: configs/config.yaml anomaly.residual.ensemble (F13-ens ağırlıkları) -->·ŷ_F10 + 0,2<!-- kaynak: configs/config.yaml anomaly.residual.ensemble (F13-ens ağırlıkları) -->·ŷ_F5. Ağırlıklar, XGBoost'u da içeren üç üyeli bir ızgaradaki 66<!-- kaynak: results/tables/F13-ens_weight_grid_val.csv --> birleşim arasından doğrulama MAE'siyle seçilmiş; en iyi birleşimde XGBoost'un ağırlığı 0,0<!-- kaynak: results/tables/F13-ens_weight_grid_val.csv (val MAE en düşük satır) --> çıkmıştır.

Şebeke verisinde Seasonal Naive 24 ve 168 ile Ridge, XGBoost, LSTM, Seq2Seq-LSTM ve F13-ens kullanılmıştır. Öğrenen modeller hanede seçilen hiperparametrelerle yalnız şebeke eğitim kümesinde yeniden eğitilmiş, topluluk ağırlıkları aynen alınmıştır; yeni bir arama yapılmamıştır.

### 4.5 Anomali tespit yöntemleri

**Sentetik anomali enjeksiyonu.** Hane verisinde gerçek etiket olmadığından doğrulama ve test kümelerinin kopyalarına dört tür anomali eklenmiştir: kısa ani tepe (spike), düşüş/kesinti (drop), seviye kayması (level shift) ve gece saatlerinin gündüz düzeyine çekildiği desen anomalisi. Ana senaryoda tepe ve seviye kaymasının büyüklüğü, eğitim kümesinden saat × haftanın günü için hesaplanan tüketim standart sapmasına (σ) göre verilmiştir. Böylece anomali, o saatin olağan oynaklığının dışında kalan sapma olarak tanımlanmıştır. Sabit çarpanlı ve daha küçük büyüklüklerin kullanıldığı ikinci bir "zor" senaryo da aynı eşiklerle değerlendirilmiş; sonuçları Ek A'da (Tablo A1) verilmiştir. Her kopyada saatlerin yaklaşık %2,5'i<!-- kaynak: configs/config.yaml injection.target_ratio --> (en çok %3<!-- kaynak: configs/config.yaml injection.max_ratio -->) etkilenmiştir. Ana senaryoda val-dev için 10<!-- kaynak: configs/config.yaml protocol.scenarios.main.seeds -->, val-hold için 10<!-- kaynak: configs/config.yaml protocol.scenarios.main.seeds --> ve test için 5<!-- kaynak: configs/config.yaml protocol.scenarios.main.seeds --> farklı enjeksiyon seed'i kullanılmıştır. Seed'ler yalnız anomalilerin yerini ve büyüklüğünü belirler; kümelerin bağımsızlığı zaman ayrımıyla sağlanmıştır. Şekil 11'de dört anomali türü birer örnekle gösterilmiştir.

![Şekil 11](figures/G14_sentetik_anomali_turleri.png)

**Şekil 11.** Ana senaryodaki dört sentetik anomali türünden birer örnek.<!-- görsel: docs/rapor/figures/G14_sentetik_anomali_turleri.png -->

**Karşılaştırılan yöntemler.** A0, her saati önceki 7<!-- kaynak: configs/config.yaml anomaly.zscore_window / 24 --> günün aynı saatleriyle karşılaştıran hareketli z-skorudur (std alt sınırı 0,05<!-- kaynak: configs/config.yaml anomaly.zscore_min_std --> kW). A1, son 24 saatin istatistikleri ve takvimden oluşan özniteliklere uygulanan Isolation Forest'tır [37] (200<!-- kaynak: configs/config.yaml anomaly.isolation_forest --> ağaç, ağaç başına 256<!-- kaynak: configs/config.yaml anomaly.isolation_forest --> örnek). A2, Bölüm 4.3'teki LSTM-Autoencoder'dır. A5-mean-z, A0 ile A3'ün topluluk varyantının z ölçeğindeki ortalamasıdır.

**Final yöntem: A3-s2s-norm.** Tahmin tabanlı anomali tespitinde LSTM'nin tahmin hatası anomali skoru olarak kullanılır [33], [34]. Bu çalışmada her saat t için F10-opt modeli yalnız t'den önceki 48<!-- kaynak: models/F10-opt_best.pt (forecast.lookback) --> saatle bir saat ileri tahmin ŷ(t) üretir. Mutlak artık |y(t) − ŷ(t)|, günün saati ve haftanın günü hücresindeki olağan artık büyüklüğüne bölünerek normalize edilir: s(t) = |y(t) − ŷ(t)| / σ_OOF(saat, gün). Skor yalnız geçmişe bakan 3<!-- kaynak: results/tables/anomaly_protocol_selection.csv --> saatlik hareketli ortalamayla yumuşatılır ve 3,558<!-- kaynak: results/tables/anomaly_protocol_selection.csv --> eşiğini aşan ardışık saatler tek bir alarm bloğu sayılır (Şekil 12).

![Şekil 12](figures/G06_artik_skoru_akisi.png)

**Şekil 12.** Final hane anomali yöntemi A3-s2s-norm'un skor akışı.<!-- görsel: docs/rapor/figures/G06_artik_skoru_akisi.png -->

Normalizasyondaki σ_OOF, eğitim kümesinin son 12<!-- kaynak: configs/config.yaml optuna.cv_months --> ayında 3<!-- kaynak: configs/config.yaml optuna.cv_folds --> katlı zamansal çapraz doğrulamanın kat dışı (out-of-fold, OOF) artıklarından hesaplanmıştır. Her katta model yalnız o kattan önceki veriyle eğitilmiş, kat saatlerindeki artıklar bu modelle üretilmiştir. Bunun nedeni, bütün eğitim kümesiyle eğitilmiş modelin aynı saatlerdeki artıklarının, model bu saatleri gördüğü için olduğundan küçük çıkması ve skorları şişirmesidir. Aynı fikrin iki varyantı da karşılaştırılmıştır: F13-ens artığı (A3-ens-norm) ve 24 ufkun artıklarının ortalaması (A3-s2s-hmean).

### 4.6 LEAD modelleri

LEAD'de değerlendirme protokolü modeller eğitilmeden önce yazılmıştır. Karşılaştırılan modeller şunlardır:

- **L0 – kurallar:** her saate "normal" diyen model; önceki saat eksikse alarm veren R1; son k saat aynı değerdeyse alarm veren R2; ikisinin birleşimi R3 ve hanedeki tanımla hareketli z-skoru (A0). Etiketlerin büyük kısmı veri kalitesi olayı olduğundan bu kurallar gerekli bir alt sınırdır.
- **L1 – LightGBM** [27]: geçmiş gecikmeler, gecikme farkları, takvim ve (full sette) eksiklik ve sabitlik bayraklarıyla çalışan denetimli sınıflandırıcı. **behavior** setinde eksiklik ve sabitlikle ilgili bütün öznitelikler çıkarılmıştır; amaç, modeli veri kalitesi kısayolları yerine tüketim davranışına yöneltmektir. LEAD yarışmasının birinci çözümü ağaç tabanlı olduğu için güçlü bir referans olarak seçilmiştir.
- **L2 – GRU:** Bölüm 4.3'teki sinir ağı sınıflandırıcısı (full ve behavior); ders kapsamındaki ana sinir ağıdır ve ham dizi penceresinden öznitelik çıkarmadan öğrenir.
- **L4 / L4-semi – tahmin artığı:** hanedeki F10 yapısıyla eğitim binalarında eğitilen Seq2Seq tahmin modelinin bir saat ileri mutlak hatası, binanın son 168<!-- kaynak: configs/lead.yaml a3.residual_scale_hours --> saatindeki hata ölçeğine bölünür. L4 etiket kullanmaz; L4-semi'de eğitim binalarının etiketli anomali saatleri eğitim hedeflerinden çıkarılır. Amaç, hanedeki tahmin artığı fikrini gerçek etiketlerle sınamaktır.
- **L5 – topluluk:** L1 ve L2 olasılıklarının doğrulamada seçilen ağırlıkla ortalaması; GRU'nun LightGBM'e ek bilgi katıp katmadığını ölçer.
- **L-FE – öznitelik mühendisliği:** değer değişimi, kayan istatistikler, ölçekten bağımsız düzey, haftalık profil sapması, eksiklik bağlamı, bina kullanım türü ve L4-semi skoru olmak üzere yedi öznitelik grubu (G1–G7), yalnız eğitim binalarında 3<!-- kaynak: configs/lead.yaml budget.cv_folds --> katlı gruplu çapraz doğrulamayla ileri ablasyon yöntemiyle seçilmiştir. Seçilen setle L1-FE, L2-FE ve L5-FE kurulmuştur.
- **Isolation Forest** yalnız LEAD veri makalesindeki sonuçlarla kıyas için, **L1-OFF** ise yalnız Kaggle koşullarına yaklaşan literatür kıyası için raporlanmıştır; ikisi de seçime katılmamıştır.

L-FE aşaması, `other` alt türüne yönelik iyileştirme turu (L1-I, L2-I) ve L1-OFF, doğrulama sonuçları görüldükten **sonra**, ancak test kümesine hiç dokunulmadan protokole eklenmiştir.

### 4.7 Modellerin seçilme gerekçeleri

Her model belirli bir soruyu yanıtlamak ve belirli bir referansa karşı sınanmak için projeye alınmıştır. Tablo 5'te hane ve şebeke modellerinin seçilme gerekçesi, yanıtladığı soru ve karşılaştırıldığı referans özetlenmiştir; LEAD modellerinin gerekçeleri Bölüm 4.6'daki listede verilmiştir.

**Tablo 5.** Modellerin seçilme gerekçeleri, yanıtladıkları sorular ve karşılaştırıldıkları referanslar.

| Model | Neden seçildi | Yanıtladığı soru | Karşılaştırıldığı referans |
|---|---|---|---|
| Persistence, Seasonal Naive 24 / 168 | Günlük ve haftalık otokorelasyon tepeleri nedeniyle dünün ve geçen haftanın aynı saati güçlü ve parametresiz bir tahmindir. | Öğrenen modeller periyodik tekrardan daha fazlasını yakalıyor mu? | – (alt sınır) |
| Ridge (F3-cal) | Basit doğrusal modellerin karmaşık ağlarla yarışabildiği bilindiğinden yorumlanabilir bir doğrusal referanstır. | Doğrusal olmayan ağların katkısı var mı? | Seasonal Naive 168 |
| XGBoost (F12-L336) | Sinir ağlarını güçlü ve hızlı bir ağaç topluluğuna karşı da sınamak için seçilmiştir. | Sinir ağları güçlü bir ağaç modelini geçiyor mu? | Ridge, Seasonal Naive 168 |
| MLP (F4) | Zaman sırasını dikkate almayan en basit sinir ağı olarak tekrarlayan yapının katkısını ayırır. | Tekrarlayan bağlantıların katkısı var mı? | Ridge, LSTM |
| LSTM (F5-opt) | Kapı yapısıyla uzun bağımlılıkları öğrenen, ders konusunun temel mimarisidir. | AS1: kapılı ağlar naif ve klasik yöntemleri geçiyor mu? | Seasonal Naive 168, Ridge, XGBoost |
| GRU (F6-C) | LSTM ile aynı başlıkla, daha az kapı ve parametreyle kurulmuştur. | AS2: GRU, LSTM'ye göre doğruluk ve maliyet bakımından farklı mı? | LSTM |
| Seq2Seq-LSTM (F10-opt) | Çözücü, önceden bilinen takvimi ufkun her saatine ayrı adımda taşır. | Gelecek takvimini kullanan yapı doğrudan çıktıyı geçiyor mu? | LSTM, XGBoost |
| CNN-LSTM (F11) | IHEPC literatüründe sık önerilen, yerel örüntüleri evrişimle özetleyen bir mimaridir. | Evrişim katmanı LSTM'ye katkı veriyor mu? | LSTM |
| F13-ens | Farklı hata yapan iki modelin doğrulamada ağırlıklandırılan ortalaması varyansı azaltır. | Topluluk, en iyi tekil modelden daha iyi ve kararlı mı? | F10-opt, F5-opt |
| A0 hareketli z-skoru | Aynı saatin geçmişiyle karşılaştıran en basit istatistiksel yöntemdir. | Karmaşık yöntemler basit bir istatistiği geçiyor mu? | – (alt sınır) |
| A1 Isolation Forest | Etiketsiz anomali tespitinde yaygın ve hızlı bir klasik makine öğrenmesi yöntemidir. | AS3: klasik makine öğrenmesi ile derin yöntemler arasında fark var mı? | A0 |
| A2 LSTM-Autoencoder | Olağan deseni etiketsiz öğrenen yeniden yapılandırma tabanlı derin yöntemin temsilcisidir. | AS3: yeniden yapılandırma tabanlı derin yöntem başarılı mı? | A0, A1 |
| A3-s2s-norm (final) | Tahmin modelini anomali tespitine bağlar ve artığı saat × gün oynaklığına göre normalize eder. | AS3: tahmin artığı istatistiksel yöntemleri geçiyor mu? | A0, A1, A2 |
| A5-mean-z | İstatistiksel skor ile tahmin artığının farklı anomali türlerindeki güçlerini birleştirir. | İki skorun birleşimi tekil skorları geçiyor mu? | A0, A3 |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

### 4.8 Hiperparametre arama

Hiperparametre seçimi iki düzeyde yapılmıştır. İlk düzeyde küçük ızgaralar doğrulama MAE'siyle karşılaştırılmıştır: Ridge düzenlileştirme katsayısı, MLP gizli katman boyutları ve 48<!-- kaynak: results/experiments.csv (F10-L* lookback ızgarası) -->, 168<!-- kaynak: results/experiments.csv (F10-L* lookback ızgarası) --> ve 336<!-- kaynak: results/experiments.csv (F10-L* lookback ızgarası) --> saatlik pencere uzunlukları. Bu aşamada eğitim örneklerinin karıştırılması, bilinen gelecek öznitelikleri, artık hedef ve C öznitelik seti de sırayla denenmiş, her adımda bir önceki adımın en iyi ayarı korunmuştur. İkinci düzeyde doğrulamada en iyi iki model (Seq2Seq-LSTM ve LSTM) için Optuna [68] ile model başına 20<!-- kaynak: configs/config.yaml optuna.n_trials --> deneme yapılmıştır. Arama TPE örnekleyicisi ve MedianPruner ile yürütülmüş; Seq2Seq'te 6<!-- kaynak: results/tables/optuna_seq2seq_trials.csv -->, LSTM'de 3<!-- kaynak: results/tables/optuna_lstm_trials.csv --> deneme erken kesilmiştir. Doğrulama kümesine aşırı uyumu önlemek için amaç ölçütü olarak gerçek doğrulama kümesi değil, eğitim kümesinin son 12<!-- kaynak: configs/config.yaml optuna.cv_months --> ayında 3<!-- kaynak: configs/config.yaml optuna.cv_folds --> katlı genişleyen pencere çapraz doğrulamasının ortalama MAE'si kullanılmıştır. Doğrulama kümesi yalnız seçilen ayarı doğrulamak için kullanılmıştır. Denenen her yapılandırma deney kaydına ayrı satır olarak yazılmış, iyileştirme sağlamayanlar silinmemiştir; hane deney kaydı 197<!-- kaynak: results/experiments.csv (satır sayısı; Optuna denemeleri dahil) --> satır içermektedir.

LEAD'de LightGBM için 20<!-- kaynak: configs/lead.yaml lightgbm.optuna_trials -->, GRU için hesaplama bütçesi nedeniyle 6<!-- kaynak: configs/lead.yaml deep.optuna_trials --> Optuna denemesi yapılmıştır. Aramalar yalnız eğitim binalarında, bina gruplu 3<!-- kaynak: configs/lead.yaml budget.cv_folds --> katlı çapraz doğrulamayla ve PR-AUC amacıyla yürütülmüş; eğitimde bütün pozitifler ile negatiflerin %20'si<!-- kaynak: configs/lead.yaml budget.negative_fraction --> kullanılmıştır. GRU için deneme sayısının düşük tutulması ayarı yetersiz bırakmış olabilir; bu durum bir sınırlılık olarak kaydedilmiştir. LEAD deney kaydı 62<!-- kaynak: results/lead/experiments.csv (satır sayısı) --> satır içermektedir.

### 4.9 Seçim kuralları ve test protokolü

Bütün seçimler yalnız doğrulama verisiyle yapılmış, her veri setinde test kümesi bütün kararlar sabitlendikten sonra yalnız bir kez kullanılmıştır. Test sonuçlarına göre hiçbir seçim değiştirilmemiştir.

**Hane tahmini.** Final model, doğrulama MAE'si en düşük model olarak seçilmiştir. Tek seed ile görülen küçük farkların seed'ler arası oynaklık içinde kalabildiği görüldüğünden F10-opt, F5-opt ve F13-ens üç seed ile eğitilip değerlendirilmiştir.

**Hane anomali.** Yumuşatma penceresi ve eşik yalnız val-dev'de, ana senaryonun 10<!-- kaynak: configs/config.yaml protocol.scenarios.main.seeds --> kopyasında seçilmiştir. Eşik, kopyaların birleşik olay F1'ini en büyük yapan değer olarak 300<!-- kaynak: configs/config.yaml protocol.threshold_quantiles --> noktalı bir yüzdelik ızgarasında aranmıştır. Final yöntem kuralına göre val-dev'de ortalama olay F1'i en yüksek yöntem referans alınır. Referansa göre eşleştirilmiş seed farkı |ort(Δ)| ≤ 2<!-- kaynak: configs/config.yaml protocol.noise_se_multiplier -->·std(Δ)/√n koşulunu sağlayan yöntemler gürültü düzeyinde sayılır ve bunların arasından en basiti seçilir (basitlik sırası: A0 < A1 < A2 < A3-s2s-norm < A3-s2s-hmean < A3-ens-norm < A5-mean-z). İlk protokolde gürültü ölçütü |ort(Δ)| ≤ std(Δ) idi ve bu kurala göre A0 (6,581<!-- kaynak: results/tables/anomaly_protocol_selection.csv --> eşiğiyle) seçiliyordu. Bu ölçüt seed sayısı arttıkça gevşediği için standart hata tabanlı ölçütle değiştirilmiş (revizyon 1) ve seçim A3-s2s-norm olmuştur. Revizyon val-hold sonuçları görüldükten sonra yapıldığından val-hold seçim açısından tam bağımsız sayılmamaktadır; test kümesi bu süreçte kullanılmamıştır.

**Şebeke.** Hanede seçilen yöntemler, hiperparametreler, topluluk ağırlıkları ve anomali senaryosu aynen uygulanmış; şebeke verisinde yöntem seçimi yapılmamıştır. Yalnız yumuşatma penceresi ve anomali eşiği, hanedeki kuralla şebekenin kendi doğrulama kümesinde belirlenmiştir.

**LEAD.** Karşılaştırmalar doğrulama binalarında, 3<!-- kaynak: configs/lead.yaml split.seeds --> bölme seed'i üzerinde, aynı gürültü ölçütüyle yapılmıştır. İlk protokolde ölçüt genel PR-AUC idi; bu kurala göre L1-FE (full) seçilecekti. Doğrulama sonuçları görüldükten sonra, ancak testten önce, kural değiştirilmiştir; bu değişiklik "sonradan değiştirilen seçim kuralı" olarak kaydedilmiştir. Geçerli kural dört adımlıdır: (1) `other` PR-AUC'si en yüksek modele göre gürültü düzeyindeki modeller aday kümesini oluşturur; (2) bu küme genel PR-AUC'ye göre aynı biçimde daraltılır; (3) kalan adaylar arasında sinir ağı katkısı olan bir model varsa seçim yalnız bunlar arasından yapılır; (4) en basit model seçilir. Üçüncü adım, ders kapsamı gereği sinir ağına yalnız istatistiksel olarak ayırt edilemeyen farklarda öncelik tanır.

Final LEAD modelinin LightGBM (L1 behavior) olmasının nedeni bu kuralın işleyişidir. Birinci adımda `other` PR-AUC değerleri modelleri ayırt edememiş; ikinci adımda genel PR-AUC'ye göre yalnız L1 behavior, L1-I full, L1-FE full ve L5-FE full aday kalmıştır. L5-FE full bir GRU içerse de 3<!-- kaynak: configs/lead.yaml split.seeds --> seed'in 2<!-- kaynak: results/lead/tables/val_results.csv (L5-FE full, w_L1 = 1,0 olan seed sayısı) --> tanesinde topluluk ağırlığının tamamını LightGBM'e verdiği için protokole göre sinir ağı sayılmamış ve üçüncü adım uygulanmamıştır. Saf sinir ağı modelleri (L2, L2-FE), referansa göre seed başına eşleştirilmiş farkları gürültü sınırını aştığı için elenmiştir; eleme ortalamalarla değil eşleştirilmiş farkla yapıldığından, ortalama genel PR-AUC'si L1 behavior'dan yüksek olan L2-FE full elenmiş, farkı seed'den seed'e çok değişen L1 behavior ise gürültü düzeyinde kalmıştır (seed başına farklar Ek A, Tablo A2). Kalan LightGBM modelleri arasında basitlik sırasıyla öznitelik mühendisliği içermeyen L1 behavior seçilmiştir.

## 5. Deney Düzeni ve Metrikler

### 5.1 Tahmin metrikleri

Tahmin hatası MAE, RMSE, R², MAPE* ve sMAPE ile ölçülmüştür. MAE, kW biriminde doğrudan yorumlanabildiği için ana metrik ve model seçim ölçütüdür; RMSE büyük hataları daha çok cezalandırdığı için tepe tüketim açısından ayrıca raporlanmıştır. Sıfıra yakın gerçek değerlerde MAPE aşırı büyüdüğünden [61], MAPE* yalnız gerçek değeri 0,1<!-- kaynak: configs/config.yaml evaluation.mape_min_y --> kW'tan büyük saatlerde hesaplanmış ve sMAPE ile desteklenmiştir; şebeke düzeyinde bu eşik etkisizdir. Metrikler üç düzeyde raporlanmıştır: (a) her tahminin yalnız ilk saati (h = 1), (b) 24 saatlik ufkun tamamı (ana düzey) ve (c) gece yarısı başlayan pencerelerde günlük toplam enerji (kWh). Hatanın ufka göre değişimi de incelenmiştir. Modellerin naif yönteme göre kazancı, Seasonal Naive 168'in aynı pencerelerdeki MAE'sine göre yüzde azalma olarak verilmiştir.

### 5.2 Anomali metrikleri

Hane anomali tespitinde ana metrik **olay F1**'dir. Olay, aynı türden ardışık etiketli saatlerdir. Olay duyarlılığı (recall), en az bir saati alarm alan olayların oranıdır; olay kesinliği (precision), gerçek bir anomaliyle kesişen alarm bloklarının bütün alarm bloklarına oranıdır. Bu tanım, uzun süren bir seviye kaymasının nokta düzeyindeki duyarlılığı kısa olaylara göre çok daha fazla etkilemesi ve pratikte asıl sorunun kaç olayın fark edildiği olması nedeniyle seçilmiştir. Yakalanan olayın bütün saatlerini doğru sayan "point adjustment" uygulaması rastgele bir skoru bile yüksek gösterebildiğinden [62] nokta metriklerine uygulanmamıştır. Alarm blokları bir olayın içinde parçalandığında olay kesinliği şişebileceği için, her olayı bir kez sayan ek bir olay sayımlı F1 de yan tabloda raporlanmıştır.

Eşikten bağımsız ölçüler olarak ROC-AUC ve PR-AUC kullanılmıştır. Anomaliler saatlerin küçük bir bölümünü oluşturduğundan ROC-AUC, çok sayıdaki doğru negatif nedeniyle yüksek çıkabilir. PR-AUC pozitif sınıfa odaklanır ve rastgele bir skorun PR-AUC'si yaklaşık olarak pozitif oranına eşittir; bu nedenle PR-AUC her zaman bu taban değerle birlikte yorumlanmıştır. Nokta düzeyinde kesinlik, duyarlılık, F1 ve tür bazında olay duyarlılığı da raporlanmıştır.

### 5.3 LEAD metrikleri

LEAD'de metrikler genel olarak ve her alt tür (gap_edge, frozen, other) için ayrı hesaplanmıştır. Bir alt türün metriğinde pozitifler yalnız o alt türün anomali saatleri, negatifler bütün normal saatlerdir; diğer alt türlerin anomali saatleri o hesaptan çıkarılır. Kaggle ve literatürle kıyas için genel ROC-AUC, yorum için PR-AUC kullanılmış; birincil metrik `other` dilimindeki PR-AUC olarak belirlenmiştir. Eşik, her model için doğrulama binalarında nokta F1'ini en büyük yapan değerdir ve test binalarına aynen uygulanmıştır. Ayrıca olay duyarlılığı ve her test binasında ayrı hesaplanan bina bazında F1 raporlanmıştır. Olaylar ayrıca iki dilime ayrılmıştır: başka bir binada aynı saatte başlayan bir olay varsa olay **paylaşılan**, yoksa **tekil** sayılmış ve her anomali saati ait olduğu olayın dilimini almıştır. Paylaşılan olaylar çoğunlukla aynı sitedeki ortak veri olaylarına karşılık gelir. Bu ayrım yalnız doğrulama ve test parçalarının bileşimini betimlemek için kullanılmıştır (Bölüm 6.4). Behavior setindeki modellerin gap_edge ve frozen dilimlerindeki duyarlılığı, modelin eksiklik ve sabitlik kısayollarını dolaylı yoldan kullanıp kullanmadığını göstermek için ayrıca incelenmiştir.

### 5.4 Seed'ler ve belirsizlik

Üç tür seed kullanılmıştır. Model seed'leri (42, 7 ve 2026) final tahmin modellerinin başlangıç ağırlıklarını ve eğitim sırasını belirler. Enjeksiyon seed'leri sentetik anomalilerin yerini ve büyüklüğünü belirler. LEAD bölme seed'leri binaların eğitim, doğrulama ve test parçalarına dağılımını belirler. Raporda "ortalama ± değer" biçiminde verilen belirsizlikler seed'ler arası **standart sapmadır**; standart hata ya da güven aralığı değildir.

İki yöntemin farkı, aynı seed'lerdeki eşleştirilmiş farklarla değerlendirilmiştir. Δ seed başına fark olmak üzere |ort(Δ)| ≤ 2<!-- kaynak: configs/config.yaml protocol.noise_se_multiplier -->·std(Δ)/√n ise fark gürültü düzeyinde sayılmıştır. Bu ölçüt, ortalama farkın yaklaşık iki standart hata içinde kalmasına karşılık gelir; biçimsel bir hipotez testi değil, önceden sabitlenmiş bir karar kuralıdır.

### 5.5 Donanım ve yazılım

Deneyler Python, PyTorch, scikit-learn, XGBoost, LightGBM ve Optuna ile yürütülmüştür. Derin tahmin modellerinin final eğitimleri NVIDIA RTX 2050 GPU üzerinde (CUDA), XGBoost ve LSTM-Autoencoder eğitimleri CPU üzerinde yapılmıştır. Kayıtlı eğitim süreleri F10-opt için 16<!-- kaynak: results/experiments.csv (F10-opt, train_time_s) --> s, F5-opt için 48<!-- kaynak: results/experiments.csv (F5-opt, train_time_s) --> s, F6-C için 38<!-- kaynak: results/experiments.csv (F6-C, train_time_s) --> s (GPU) ve A2 için 244<!-- kaynak: results/experiments.csv (A2, train_time_s) --> s'dir (CPU). Bu süreler farklı pencere uzunlukları, öznitelik setleri ve erken durdurma noktalarıyla elde edildiğinden mimarilerin hızını doğrudan karşılaştırmamaktadır. XGBoost çıktısının iş parçacığı sayısına bağlı olduğu ölçülmüş, bu nedenle karşılaştırmalı koşularda iş parçacığı sayısı sabitlenmiştir. Kod, yapılandırma dosyaları ve deney kayıtları proje deposunda bulunmaktadır [69].

## 6. Sonuçlar

Bu bölümde her veri setinde doğrulama ve test sonuçları yan yana verilmiştir. Test kümeleri, Bölüm 4.9'daki bütün seçimler sabitlendikten sonra bir kez kullanılmıştır. Test sonrasında yapılan ve hiçbir seçimi değiştirmeyen gözlemler Bölüm 6.5'te ayrıca etiketlenmiştir.

Dönemlerin mevsimi sonuçların yorumunda belirleyicidir. Doldurulmamış saatlerde ortalama tüketim val-dev döneminde 1,26<!-- kaynak: data/processed/hourly.parquet (doldurulmamış saatler, betikle) --> kW, val-hold döneminde 1,31<!-- kaynak: data/processed/hourly.parquet (doldurulmamış saatler, betikle) --> kW, ağırlıklı olarak ilkbahar ve yazı kapsayan test döneminde ise 0,97<!-- kaynak: data/processed/hourly.parquet (doldurulmamış saatler, betikle) --> kW'tır. Gündüz saatlerinde (08–20) ortalama tüketim val-dev'de 1,58<!-- kaynak: data/processed/hourly.parquet (doldurulmamış saatler, betikle), 08–20 saatleri --> kW iken testte 1,12<!-- kaynak: data/processed/hourly.parquet (doldurulmamış saatler, betikle), 08–20 saatleri --> kW'a düşmektedir.

### 6.1 Hane: 24 saatlik tahmin

Tablo 6'da bütün tahmin modellerinin doğrulama ve test sonuçları verilmiştir. Final model F13-ens, testte 0,406<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> ± 0,005<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW MAE ile bütün modeller arasında en düşük ortalama mutlak hatayı vermiştir. Haftalık mevsimsel naif yönteme (SN168) göre kazanç doğrulamada %25,6<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->, testte %26,0<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> olmuş; doğrulamadaki kazanç testte korunmuştur. Testte daha güçlü bir referans olan SN24'e göre de kazanç %20,6<!-- kaynak: results/tables/final_forecast_val_vs_test.csv (1 − F13-ens test MAE / SN24 test MAE, betikle) --> olmuştur. Bütün sinir ağları (MLP, LSTM, GRU, Seq2Seq, CNN-LSTM) ve XGBoost, Ridge ile naif yöntemlerden daha düşük hata vermiştir. Şekil 13'te modellerin doğrulama ve test MAE'leri karşılaştırılmıştır.

**Tablo 6.** Hane tahmin modellerinin doğrulama ve test sonuçları (24 saat ufuk; üç seed'li modellerde seed ortalaması).

| Model | Seed | Val MAE | Test MAE | Test MAE std | Val RMSE | Test RMSE | Val R² | Test R² | SN168'e göre val (%) | SN168'e göre test (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| F0 Persistence | 1 | 0,960 | 0,692 | – | 1,254 | 0,942 | -0,888 | -0,749 | -54,4 | -26,0 |
| F1 Seasonal Naive 24 | 1 | 0,691 | 0,512 | – | 0,990 | 0,760 | -0,177 | -0,137 | -11,2 | 6,8 |
| F2 Seasonal Naive 168 | 1 | 0,622 | 0,549 | – | 0,905 | 0,795 | 0,016 | -0,244 | 0,0 | 0,0 |
| F3-cal Ridge | 1 | 0,582 | 0,467 | – | 0,761 | 0,612 | 0,305 | 0,262 | 6,4 | 15,0 |
| F4 MLP (fut) | 1 | 0,502 | 0,432 | – | 0,686 | 0,584 | 0,435 | 0,328 | 19,3 | 21,4 |
| F5-opt LSTM | 3 | 0,481 | 0,413 | 0,005 | 0,682 | 0,581 | 0,441 | 0,336 | 22,6 | 24,8 |
| F6-C GRU | 1 | 0,488 | 0,417 | – | 0,682 | 0,581 | 0,442 | 0,335 | 21,5 | 24,1 |
| F10-opt Seq2Seq | 3 | 0,469 | 0,414 | 0,007 | 0,691 | 0,612 | 0,427 | 0,263 | 24,6 | 24,7 |
| F11-L48 CNN-LSTM | 1 | 0,484 | 0,426 | – | 0,682 | 0,582 | 0,442 | 0,334 | 22,2 | 22,4 |
| F12-L336 XGBoost | 1 | 0,500 | 0,416 | – | 0,681 | 0,568 | 0,444 | 0,364 | 19,6 | 24,2 |
| F13-ens (final) | 3 | 0,463 | 0,406 | 0,005 | 0,679 | 0,598 | 0,447 | 0,297 | 25,6 | 26,0 |
<!-- kaynak: docs/rapor/tables/T04_hane_tahmin_val_test.md -->

![Şekil 13](figures/G12_tahmin_model_karsilastirma.png)

**Şekil 13.** Hane tahmin modellerinin doğrulama ve test MAE değerleri.<!-- görsel: docs/rapor/figures/G12_tahmin_model_karsilastirma.png -->

Final model her metrikte birinci değildir. Testte RMSE ve R²'de en iyi model XGBoost'tur (0,568<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW ve 0,364<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->); F13-ens'in değerleri 0,598<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW ve 0,297'dir<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->. Bunun **olası açıklaması**, F10-opt'un L1 kaybıyla eğitilmiş olmasıdır: L1 kaybı medyana yakın tahmin ürettiği için tepe tüketimler küçük tahmin edilir ve büyük hatalar RMSE'yi büyütür. Aynı desen doğrulamada da görülmüştür (F10-opt doğrulama RMSE'si 0,691<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW, derin modeller arasında en yüksek değerdir). Ayrıca doğrulamada F10-opt'un F5-opt'a göre üstünlüğü testte kaybolmuş, iki model testte aynı düzeyde kalmıştır (0,414<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> ve 0,413<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW).

Testte bütün modellerin MAE'si doğrulamadan düşük, R²'si ise yine düşüktür. Yaz tüketimi daha düşük ve daha az oynak olduğundan mutlak hatalar küçülmekte, ancak açıklanacak varyans da azaldığı için R² düşmektedir. Bu nedenle dönemler arası MAE farkı "iyileşme" olarak okunmamış, karşılaştırmalar aynı dönemdeki SN168'e göre yapılmıştır.

Tablo 7'de final model ve referanslar üç düzeyde verilmiştir. Bir saat ilerideki hata, 24 saatlik ortalamadan belirgin biçimde düşüktür ve hata ufuk uzadıkça artmaktadır (Şekil 14). Günlük toplam enerjide ise en iyi model XGBoost'tur; F13-ens bu düzeyde üyesi F5-opt'un da gerisinde kalmıştır. Topluluk ağırlıkları saatlik MAE için seçildiğinden günlük toplamı optimize etmemektedir; Seq2Seq modelinin tepe saatlerdeki düşük tahmininin gün boyunca toplanarak büyümesi de etkili olabilir, ancak bu ayrıca analiz edilmemiştir.

**Tablo 7.** F13-ens ve seçili modellerin üç düzeydeki test sonuçları (günlük toplam kWh, diğerleri kW).

| Model | h = 1 MAE | h = 1 R² | 24 saat MAE | 24 saat R² | Günlük toplam MAE (kWh) | Günlük toplam R² |
|---|---|---|---|---|---|---|
| F13-ens (final) | 0,336<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,527<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,406<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,297<!-- kaynak: results/tables/forecast_levels_test.csv --> | 4,38<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,330<!-- kaynak: results/tables/forecast_levels_test.csv --> |
| F10-opt Seq2Seq | 0,339<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,514<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,414<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,263<!-- kaynak: results/tables/forecast_levels_test.csv --> | 4,62<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,269<!-- kaynak: results/tables/forecast_levels_test.csv --> |
| F5-opt LSTM | 0,343<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,538<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,413<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,336<!-- kaynak: results/tables/forecast_levels_test.csv --> | 4,03<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,416<!-- kaynak: results/tables/forecast_levels_test.csv --> |
| F12-L336 XGBoost | 0,321<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,578<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,416<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,364<!-- kaynak: results/tables/forecast_levels_test.csv --> | 3,62<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,506<!-- kaynak: results/tables/forecast_levels_test.csv --> |
| F1 Seasonal Naive 24 | 0,512<!-- kaynak: results/tables/forecast_levels_test.csv --> | -0,136<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,512<!-- kaynak: results/tables/forecast_levels_test.csv --> | -0,137<!-- kaynak: results/tables/forecast_levels_test.csv --> | 4,47<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,186<!-- kaynak: results/tables/forecast_levels_test.csv --> |
| F2 Seasonal Naive 168 | 0,548<!-- kaynak: results/tables/forecast_levels_test.csv --> | -0,241<!-- kaynak: results/tables/forecast_levels_test.csv --> | 0,549<!-- kaynak: results/tables/forecast_levels_test.csv --> | -0,244<!-- kaynak: results/tables/forecast_levels_test.csv --> | 5,50<!-- kaynak: results/tables/forecast_levels_test.csv --> | -0,067<!-- kaynak: results/tables/forecast_levels_test.csv --> |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

![Şekil 14](figures/G13_ufka_gore_mae.png)

**Şekil 14.** Hane ve şebekede ufka göre test MAE değerleri.<!-- görsel: docs/rapor/figures/G13_ufka_gore_mae.png -->

Şekil 15'te test döneminden bir hafta için gerçek tüketim, F13-ens tahmini ve SN168 gösterilmiştir. Model günlük deseni ve gece–gündüz farkını izlemekte, ancak kısa ve yüksek tepeleri yumuşatmaktadır.

![Şekil 15](figures/G11_tahmin_ornegi_hafta.png)

**Şekil 15.** Test döneminden bir haftada gerçek tüketim, F13-ens ve SN168 tahminleri (kayıtlı modellerle çıkarım; bu grafikten sayı alınmamıştır).<!-- görsel: docs/rapor/figures/G11_tahmin_ornegi_hafta.png -->

### 6.2 Hane: anomali tespiti

Tablo 8'de bütün yöntemlerin üç dönemdeki olay F1 değerleri ve test PR-AUC ile ROC-AUC değerleri verilmiştir; Şekil 16 aynı sonuçları görselleştirmektedir. Final yöntem A3-s2s-norm'un ana senaryodaki olay F1 değeri val-dev'de 0,575<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->, val-hold'da 0,494<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->, testte ise 0,384<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv --> ± 0,170<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv --> olmuştur. **Proje hedefi olan 0,70<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H3 --> olay F1 değeri hiçbir dönemde ve hiçbir yöntemde karşılanmamıştır.**

**Tablo 8.** Hane anomali yöntemlerinin olay F1 değerleri (val-dev ve val-hold 10, test 5 enjeksiyon seed'i ortalaması) ve test PR-AUC, ROC-AUC değerleri.

| Yöntem | val-dev olay F1 | val-hold olay F1 | test olay F1 | test PR-AUC | test ROC-AUC |
|---|---|---|---|---|---|
| A0 | 0,536 | 0,289 | 0,398 | 0,148 | 0,812 |
| A1 | 0,318 | 0,250 | 0,378 | 0,316 | 0,806 |
| A2 | 0,364 | 0,208 | 0,352 | 0,329 | 0,856 |
| A3-ens-norm | 0,617 | 0,559 | 0,401 | 0,245 | 0,862 |
| A3-s2s-hmean | 0,562 | 0,417 | 0,454 | 0,264 | 0,876 |
| A3-s2s-norm | 0,575 | 0,494 | 0,384 | 0,241 | 0,864 |
| A5-mean-z | 0,642 | 0,462 | 0,463 | 0,213 | 0,873 |
<!-- kaynak: docs/rapor/tables/T05_hane_anomali.md -->

![Şekil 16](figures/G15_hane_anomali_donemler.png)

**Şekil 16.** Hane anomali yöntemlerinin üç dönemdeki olay F1 değerleri; kesikli çizgi proje hedefidir (sonuç değildir).<!-- görsel: docs/rapor/figures/G15_hane_anomali_donemler.png -->

Testte final yöntem basit z-skorundan (A0, 0,398<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->) ayırt edilememiştir: eşleştirilmiş olay F1 farkı -0,015<!-- kaynak: results/tables/anomaly_protocol_test_paired_vs_A0.csv --> ± 0,184<!-- kaynak: results/tables/anomaly_protocol_test_paired_vs_A0.csv --> olup A3, 5<!-- kaynak: configs/config.yaml protocol.scenarios.main.seeds --> seed'in yalnız 2<!-- kaynak: results/tables/anomaly_protocol_test_paired_vs_A0.csv --> tanesinde daha iyidir. Testte en yüksek olay F1 değerlerini, val-dev'de seçilmemiş olan A5-mean-z (0,463<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->) ve A3-s2s-hmean (0,454<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->) vermiştir. Eşikten bağımsız PR-AUC'de ise A3 ailesi A0'ın açıkça üzerindedir: final yöntemin PR-AUC farkı +0,093<!-- kaynak: results/tables/anomaly_protocol_test_paired_vs_A0.csv --> olup 5<!-- kaynak: configs/config.yaml protocol.scenarios.main.seeds --> seed'in 5<!-- kaynak: results/tables/anomaly_protocol_test_paired_vs_A0.csv --> tanesinde pozitiftir. Buna karşılık testte en yüksek PR-AUC değerleri A2 LSTM-Autoencoder (0,329<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->) ve A1 Isolation Forest (0,316<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->) yöntemlerine aittir; final yöntemin değeri 0,241'dir<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->. Yani A3'ün sıralama gücü A0'dan iyi, ancak bu iki yöntemden düşüktür; A2'nin skorunun tümüyle nedensel olmadığı da (Bölüm 4.3) dikkate alınmalıdır.

Tablo 9'da olay duyarlılığı anomali türüne göre verilmiştir. Final yöntemde en büyük kayıp desen anomalilerinde görülmüştür: desen duyarlılığı val-dev'de 0,90<!-- kaynak: results/tables/anomaly_protocol_val.csv --> iken testte 0,18'e<!-- kaynak: results/tables/anomaly_protocol_test.csv --> düşmüştür. Final yöntem düşüş (drop) anomalilerini ise bütün dönemlerde çok az yakalamıştır.

**Tablo 9.** Ana senaryoda anomali türüne göre olay duyarlılığı (spike / drop / seviye kayması / desen).

| Yöntem | val-dev | val-hold | test |
|---|---|---|---|
| A0 z-skoru | 0,11<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,70<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,69<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,75<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,40<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,33<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,62<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,49<!-- kaynak: results/tables/anomaly_protocol_test.csv --> |
| A1 Isolation Forest | 0,25<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,04<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 1,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,29<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,94<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,16<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,73<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_test.csv --> |
| A2 LSTM-Autoencoder | 0,07<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,25<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 1,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,35<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,06<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,20<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,88<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,08<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,05<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,05<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,95<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_test.csv --> |
| A3-s2s-norm (final) | 0,35<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,90<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,90<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,29<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,06<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,81<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,68<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,27<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,10<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,73<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,18<!-- kaynak: results/tables/anomaly_protocol_test.csv --> |
| A5-mean-z | 0,40<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 1,00<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,91<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,37<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,04<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,88<!-- kaynak: results/tables/anomaly_protocol_val.csv --> / 0,67<!-- kaynak: results/tables/anomaly_protocol_val.csv --> | 0,69<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,00<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,90<!-- kaynak: results/tables/anomaly_protocol_test.csv --> / 0,48<!-- kaynak: results/tables/anomaly_protocol_test.csv --> |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

Enjeksiyon yapılmamış test verisinde final yöntemin eşiğini yalnız 8<!-- kaynak: results/tables/anomaly_test_top_events_clean.csv (satır sayısı) --> blok geçmiştir. Bu blokların 3'ü<!-- kaynak: results/tables/anomaly_test_top_events_clean.csv (Perşembe 00:00'da başlayan bloklar, betikle) --> Perşembe gece yarısına denk gelmekte ve alt sayaç değerleri su ısıtıcı ya da klima kullanımını göstermektedir. Tekrarlayan bu desenin zamanlanmış bir cihaz ya da düzenli bir alışkanlık olması **olası bir açıklamadır**; gerçek etiket olmadığından bu yorumlar hipotez düzeyindedir.

### 6.3 Şebeke ve hane karşılaştırması

Tablo 10'da aynı yöntemlerin iki toplulaştırma düzeyindeki test sonuçları verilmiştir; MAE ölçekler arasında karşılaştırılamayacağı için MAPE*, R² ve aynı veri ile dönemdeki SN168'e göre kazanç kullanılmıştır. F13-ens'in 24 saatlik MAPE* değeri hanede %49,4<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->, şebekede %3,24<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->; R² ise sırasıyla 0,297<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> ve 0,974'tür<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->. Şebekede en iyi tahmin modeli XGBoost olmuştur (SN168'e göre kazanç %45,1<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->; F13-ens %35,4<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->).

**Tablo 10.** Aynı yöntemlerin hane ve şebeke test sonuçları (tahmin: 24 saat ufuk; anomali: ana senaryo, 5 seed).

| Görev | Model / yöntem | Ölçü | Hane | Şebeke |
|---|---|---|---|---|
| Tahmin | F13-ens (final) | MAPE* (%) | 49,4<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> | 3,24<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> |
| Tahmin | F13-ens (final) | R² | 0,297<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> | 0,974<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> |
| Tahmin | F13-ens (final) | SN168'e göre kazanç (%) | 26,0<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> | 35,4<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> |
| Tahmin | F12-L336 XGBoost | SN168'e göre kazanç (%) | 24,2<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> | 45,1<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> |
| Tahmin | F3-cal Ridge | SN168'e göre kazanç (%) | 15,0<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> | 31,3<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> |
| Tahmin | F2 Seasonal Naive 168 | MAPE* (%) | 75,2<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> | 4,67<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> |
| Anomali | A0 z-skoru | olay F1 | 0,398<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> | 0,860<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> |
| Anomali | A3-s2s-norm (final) | olay F1 | 0,384<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> | 0,927<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> |
| Anomali | A5-mean-z | olay F1 | 0,463<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> | 0,908<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> |
| Anomali | A3-s2s-norm (final) | PR-AUC | 0,241<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> | 0,978<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> |
| Anomali | A3-s2s-norm (final) | olay duyarlılığı / kesinliği | 0,36<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> / 0,42<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> | 1,00<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> / 0,86<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

Anomali tespitinde şebeke sonuçları çok daha yüksektir: final yöntemin olay F1 değeri şebekede 0,927<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> ± 0,012<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> olmuş ve A0'dan 5<!-- kaynak: configs/config.yaml protocol.scenarios.main.seeds --> seed'in 5<!-- kaynak: results/eld/tables/anomaly_test_paired_vs_A0.csv --> tanesinde daha iyi çıkmıştır (fark +0,067<!-- kaynak: results/eld/tables/anomaly_test_paired_vs_A0.csv --> ± 0,023<!-- kaynak: results/eld/tables/anomaly_test_paired_vs_A0.csv -->). Şebeke tahmininde de doğrulamadan teste bozulma görülmüştür (F13-ens MAPE* doğrulamada %2,18<!-- kaynak: results/eld/tables/forecast_levels_val.csv -->, testte %3,24<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->). Bu bozulmanın büyük kısmı Aralık ayından, özellikle toplam yükün belirgin biçimde düştüğü Noel gününe değen pencerelerden gelmektedir.<!-- kaynak: docs/hane_vs_sebeke.md §3 madde 5 (ay ve tatil ayrıştırması) --> Eğitim kümesinde yalnız iki Noel bulunması<!-- kaynak: docs/hane_vs_sebeke.md §3 madde 5 (şebeke train 2012–2013) --> ve tatil bayrağının tatilin büyüklüğünü taşımaması **olası açıklamadır**.

### 6.4 LEAD: gerçek etiketli bina verisi

Tablo 11'de LEAD modellerinin doğrulama ve test sonuçları, Tablo 12'de ise test PR-AUC değerleri alt türe göre, rastgele skorun beklenen değeri olan taban değerleriyle birlikte verilmiştir. Final model L1 behavior testte 0,899<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> ROC-AUC ve 0,646<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> genel PR-AUC vermiştir. Davranışsal (`other`) anomalilerde PR-AUC 0,051<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> ± 0,029<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> düzeyinde kalmıştır. Bu değer tabanın (0,0050<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->) yaklaşık 10<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv (PR-AUC / taban, betikle) --> katıdır, ancak mutlak olarak düşüktür. Donmuş okumalarda ise aynı modelin PR-AUC değeri 0,813'tür<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->. Genel skorun yüksekliği büyük ölçüde veri kalitesi olaylarından gelmektedir (Şekil 17).

**Tablo 11.** LEAD modellerinin doğrulama ve test sonuçları (bina bölmesi, 3 seed ortalaması).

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
| L0-R3 kural | 0,007 | 0,005 | 0,225 | 0,398 | 0,772 |
| Isolation Forest | 0,012 | 0,008 | 0,089 | 0,200 | 0,762 |
| L1-OFF (offline, yalnız kıyas) | 0,057 | 0,123 | 0,707 | 0,867 | 0,972 |
<!-- kaynak: docs/rapor/tables/T06_lead_val_test.md -->

**Tablo 12.** LEAD test PR-AUC değerleri alt türe göre (taban = pozitif oranı).

| Dilim | Taban | L1 LightGBM, behavior (final) | L1-FE LightGBM, full | L2-FE GRU, full | L5-FE LightGBM+GRU, full | L4 Seq2Seq artığı |
|---|---|---|---|---|---|---|
| gap_edge | 0,00304 | 0,252 | 0,623 | 0,379 | 0,606 | 0,175 |
| frozen | 0,015 | 0,813 | 0,958 | 0,908 | 0,953 | 0,085 |
| other | 0,00496 | 0,051 | 0,120 | 0,109 | 0,125 | 0,094 |
| genel | 0,023 | 0,646 | 0,819 | 0,768 | 0,818 | 0,158 |
<!-- kaynak: docs/rapor/tables/T07_lead_alt_turler.md -->

![Şekil 17](figures/G19_lead_alt_tur_prauc.png)

**Şekil 17.** LEAD test PR-AUC değerleri alt türe göre, taban değerleriyle.<!-- görsel: docs/rapor/figures/G19_lead_alt_tur_prauc.png -->

Sinir ağı içeren modeller testte final modelden daha yüksek değerler vermiştir: L2-FE full GRU'nun `other` PR-AUC değeri 0,109<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->, genel PR-AUC değeri 0,768'dir<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->. Ancak aynı öznitelikleri kullanan LightGBM (L1-FE full) bu GRU'dan genel PR-AUC'de daha yüksektir (0,819<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->). L5-FE full topluluğu (0,956<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> ROC-AUC) ise 3<!-- kaynak: configs/lead.yaml split.seeds --> seed'in 2<!-- kaynak: results/lead/tables/val_results.csv (L5-FE full, w_L1 = 1,0 olan seed sayısı) --> tanesinde fiilen L1-FE'dir. Etiketsiz tahmin artığı L4, genel metriklerde en zayıf modellerden biri olmasına karşın (0,158<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> genel PR-AUC) testte `other` diliminde 0,094<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> PR-AUC ve en yüksek olay duyarlılığını (0,587<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->) vermiştir; ancak bu dilimdeki kesinliği düşüktür (0,157<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->) ve doğrulamada `other` PR-AUC'si diğer modellerden ayırt edilemiyordu (0,055<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->). Bu sonuç, tahmin artığının veri kalitesi olaylarından çok davranış değişimine duyarlı olabileceğini düşündürmekle birlikte test sonrası bir gözlemdir.

Şekil 18'de görüldüğü gibi doğrulamadan teste PR-AUC değerleri hemen hemen bütün modellerde aynı yönde artmıştır; artış kurallarda (R3) ve etiketsiz modellerde de görülmektedir. Bu, farkın modelden çok parçaların bileşiminden kaynaklandığını düşündürmektedir. Tablo 13'te görüldüğü gibi test parçalarında kolay yakalanan donmuş okumaların payı daha yüksek, davranışsal anomalilerin payı daha düşüktür. Ayrıca `other` saatlerinin %28<!-- kaynak: results/lead/tables/test_split_composition.csv (val ve test parçaları) -->–39'u<!-- kaynak: results/lead/tables/test_split_composition.csv (val ve test parçaları) --> her parçanın yalnız üç binasında toplanmaktadır; 40<!-- kaynak: results/lead/tables/splits.csv (bina bölmesi, seed 42; parça başına bina sayısı betikle sayıldı) --> binalık bir parçada birkaç binanın davranışı sonucu belirlemektedir.

![Şekil 18](figures/G18_lead_val_test.png)

**Şekil 18.** LEAD'de doğrulamadan teste PR-AUC değişimi (davranışsal ve genel dilim).<!-- görsel: docs/rapor/figures/G18_lead_val_test.png -->

**Tablo 13.** LEAD doğrulama ve test parçalarının bileşimi (3 seed ortalaması; betimleyici, seçimde kullanılmamıştır).

| Parça | Donmuş okuma payı | Davranışsal (`other`) pay | Paylaşılan olay payı | `other` PR-AUC tabanı |
|---|---|---|---|---|
| Eğitim | 0,626<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,249<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,765<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,0057<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> |
| Doğrulama | 0,570<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,319<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,679<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,0073<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> |
| Test | 0,655<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,213<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,732<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> | 0,0050<!-- kaynak: results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle) --> |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

Bina bazında F1 medyanı final modelde 0,720<!-- kaynak: results/lead/tables/test_building_f1.csv (3 seed birleşik, medyan) -->, R3 kuralında 0,650<!-- kaynak: results/lead/tables/test_building_f1.csv (3 seed birleşik, medyan) --> ve L1-FE full'de 0,832<!-- kaynak: results/lead/tables/test_building_f1.csv (3 seed birleşik, medyan) --> olmuştur. Şekil 19'da seed 42 için genel ve davranışsal dilimde ROC ve PR eğrileri verilmiştir; davranışsal dilimde bütün modellerin PR eğrisi tabana yakın seyretmektedir.

![Şekil 19](figures/G20_lead_roc_pr.png)

**Şekil 19.** LEAD test ROC ve PR eğrileri (seed 42), genel ve davranışsal dilim.<!-- görsel: docs/rapor/figures/G20_lead_roc_pr.png -->

Şekil 20'de alt türlere göre en önemli öznitelikler SHAP değerleriyle [55], [56] gösterilmiştir. Davranışsal dilimde 3<!-- kaynak: configs/lead.yaml split.seeds --> seed'in 2<!-- kaynak: results/lead/tables/fe_shap_slices.csv (other dilimi, seed sayısı) --> tanesinde en önemli öznitelik, Seq2Seq tahmin artığından türetilen L4-semi skorudur (G7). Haftalık profil sapması (G4) ise 3<!-- kaynak: results/lead/tables/fe_shap_slices.csv (other dilimi, seed sayısı) --> seed'in hepsinde ilk üç öznitelik arasındadır. Boşluk kenarlarında ise önceki saatin değeri ve son boşluktan geçen süre öne çıkmaktadır. Bu çıktı L1-FE modeline aittir; final modelin kayıtlı SHAP çıktısı bulunmadığından yeniden hesaplanmamıştır.

![Şekil 20](figures/G21_lead_shap.png)

**Şekil 20.** LEAD'de alt türlere göre en önemli öznitelikler (SHAP; L1-FE, test sonrası gözlem modeli, final model değildir).<!-- görsel: docs/rapor/figures/G21_lead_shap.png -->

### 6.5 Sinir ağları, ağaç modelleri ve literatür

Tablo 14'te her veri setinde en iyi sinir ağı ile ağaç modeli karşılaştırılmıştır. Hanede sinir ağı topluluğu MAE'de, XGBoost RMSE ve R²'de öndedir. Şebekede XGBoost bütün tahmin metriklerinde öndedir; ancak orada derin modeller hanede seçilen ayarlarla, yeni arama yapılmadan kullanılmıştır. LEAD'de aynı öznitelikleri alan GRU, LightGBM'in gerisinde kalmıştır.

**Tablo 14.** Her veri setinde sinir ağı ve ağaç modeli karşılaştırması (test; "en iyi" betimleyicidir, seçim değildir).

| Veri | Ölçü (test) | Sinir ağı | Ağaç modeli | Koşul notu |
|---|---|---|---|---|
| Hane | 24 saat MAE (kW) | F13-ens: 0,406<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> | XGBoost: 0,416<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> | İkisi de hane doğrulamasında ayarlandı |
| Hane | 24 saat RMSE (kW) | F13-ens: 0,598<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> | XGBoost: 0,568<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> | F10-opt L1 kaybıyla eğitildi |
| Hane | Günlük toplam MAE (kWh) | F13-ens: 4,38<!-- kaynak: results/tables/forecast_levels_test.csv --> | XGBoost: 3,62<!-- kaynak: results/tables/forecast_levels_test.csv --> | Topluluk ağırlıkları saatlik MAE için seçildi |
| Şebeke | 24 saat MAPE* (%) | F13-ens: 3,24<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> | XGBoost: 2,76<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> | Derin modellerin ayarları hanede seçildi, şebekede arama yok |
| LEAD | Genel PR-AUC | L2-FE full (GRU): 0,768<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> | L1-FE full (LightGBM): 0,819<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> | Aynı öznitelikler; GRU için daha az Optuna denemesi |
| LEAD | `other` PR-AUC | L2-FE full (GRU): 0,109<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> | L1-FE full (LightGBM): 0,120<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> | Taban 0,0050<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

Tablo 15'te LEAD sonuçları literatürle koşul farklarıyla birlikte verilmiştir. Kaggle birincisinin 0,9866<!-- kaynak: docs/lead_sonuclar.md §5 (Fu vd. 2022 özeti: private leaderboard ROC-AUC) --> ROC-AUC değeri, etiketleri gizli farklı binalarda ve geleceğe bakan özniteliklere izin verilen koşullarda elde edilmiştir [47]. Koşulları buna en çok yaklaşan satırımız L1-OFF'tur (0,972<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->); bu satır seçime katılmamıştır. Nedensel final modelin değeri (0,899<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->) bu değerlerle doğrudan karşılaştırılamaz. Hane verisinde literatürdeki çalışmalar çoğunlukla bir adım ileri tahmin, farklı çözünürlük ya da normalize ölçekte hata kullandığından [23] sayısal kıyas yapılmamış; protokol bakımından en yakın çalışma [24] yalnız koşul olarak tabloya alınmıştır.

**Tablo 15.** LEAD ve hane sonuçlarının literatürle karşılaştırılması (koşullar farklıdır; doğrudan "daha iyi / daha kötü" sonucu çıkarılmaz).

| Çalışma | Veri ve görev | Bildirilen değer | Bu çalışmanın karşılığı | Koşul farkları |
|---|---|---|---|---|
| Fu vd. (Kaggle LEAD birincisi) [47] | LEAD, saat düzeyi denetimli sınıflandırma | ROC-AUC 0,9866<!-- kaynak: docs/lead_sonuclar.md §5 (Fu vd. 2022 özeti: private leaderboard ROC-AUC) --> | L1-OFF: 0,972<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->; final (nedensel): 0,899<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> | Etiketleri gizli farklı binalar; geleceğe bakan öznitelik serbest; yalnız ROC-AUC. Bu çalışmada 200<!-- kaynak: results/lead/tables/dataset_summary.csv --> etiketli bina kendi içinde bölündü ve ana sonuç nedenseldir |
| Buaprakhong vd. [48] | LEAD, öznitelik mühendisliği ve makine öğrenmesi | ROC-AUC 0,952<!-- kaynak: docs/lead_sonuclar.md §5 (literatür değeri); Buaprakhong vd. 2026 --> | Final: 0,899<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> | Bölme ve nedensellik koşulları bu raporda ayrıntılı olarak karşılaştırılmamıştır |
| Gulati ve Arjunan (PyOD yöntemleri) [6] | LEAD, denetimsiz yöntemler | Nokta F1 0,40<!-- kaynak: docs/lead_sonuclar.md §5 (literatür değeri); Gulati ve Arjunan 2022, PyOD -->–0,43<!-- kaynak: docs/lead_sonuclar.md §5 (literatür değeri); Gulati ve Arjunan 2022, PyOD --> | Isolation Forest: F1 0,311<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> | Gün düzeyinde etiket ve rastgele bölme; burada saat düzeyi ve bina bölmesi |
| Gasparin vd. [24] | IHEPC, gün öncesi tahmin, kronolojik test | – | F13-ens MAE 0,406<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW | Ön işleme, öznitelik ve test dönemi farklı; sayısal kıyas yapılmamıştır |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

**Test sonrası gözlemler.** Aşağıdaki gözlemler test sonuçları görüldükten sonra yapılmış, hiçbir seçimi değiştirmemiştir (Tablo 16). (1) LEAD'de doğrulamada final modelle gürültü düzeyinde olan L1-FE full, testte davranışsal dilimde 0,120<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> PR-AUC vermiş ve final modelin (0,051<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->) belirgin biçimde üzerine çıkmıştır. Testteki en yüksek nedensel genel ROC-AUC değeri L5-FE full'e aittir (0,956<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->). Protokol gereği final model değiştirilmemiştir. (2) Hanede, test sonuçları görüldükten sonra yalnız doğrulama dönemlerinde iki geliştirme denemesi yapılmıştır: yumuşatılmış ve ham skoru birlikte kullanan A6-dual ve buna düşük tüketim kuralı ekleyen A6-dual+taban. Taban kuralı ders dışından bir öğretim üyesinin önerisidir. Bu varyantlar val-hold'da final yöntemden yüksek olay F1 vermiştir (A6-dual+taban 0,635<!-- kaynak: results/tables/a6_val_summary.csv (test sonrası geliştirme; test kümesinde çalıştırılmadı) -->, A3-s2s-norm 0,494<!-- kaynak: results/tables/a6_val_summary.csv (test sonrası geliştirme; test kümesinde çalıştırılmadı) -->). Ancak taban kuralının düşüş duyarlılığı (1,00<!-- kaynak: results/tables/a6_val_summary.csv (test sonrası geliştirme; test kümesinde çalıştırılmadı) -->) büyük ölçüde enjekte düşüşün sabit ve çok düşük tanımından kaynaklanmaktadır. Varyantlar test kümesinde çalıştırılmamıştır ve final sonuç değildir.

**Tablo 16.** Test sonrası gözlemler (final sonuç değildir; A6 varyantları test kümesinde çalıştırılmamıştır).

| Gözlem | Model | other PR-AUC | genel PR-AUC | genel ROC-AUC | olay F1 |
|---|---|---|---|---|---|
| LEAD test | L1 LightGBM, behavior (final) | 0,051 | 0,646 | 0,899 | – |
| LEAD test | L1-FE LightGBM, full | 0,120 | 0,819 | 0,954 | – |
| LEAD test | L5-FE LightGBM+GRU, full | 0,125 | 0,818 | 0,956 | – |
| Hane val-hold (A6, test sonrası) | A3-s2s-norm | – | – | – | 0,494 |
| Hane val-hold (A6, test sonrası) | A5-mean-z | – | – | – | 0,462 |
| Hane val-hold (A6, test sonrası) | A6-dual | – | – | – | 0,565 |
| Hane val-hold (A6, test sonrası) | A6-dual+taban | – | – | – | 0,635 |
<!-- kaynak: docs/rapor/tables/T08_test_sonrasi_gozlemler.md -->

### 6.6 Hipotezlerin ve hedeflerin durumu

Tablo 17'de araştırma hipotezlerinin ve öneri formundaki hedeflerin durumu kanıt dosyalarıyla birlikte verilmiştir. H1 ve H2 karşılanmış, H4 kısmen karşılanmış, H3 karşılanmamıştır. H4'teki hata analizi ve demo gerçekleşmiş, ancak A3 ile v2 karşılaştırmasının uygulama ve deney betiğinde aynı kuralı kullandığının doğrulanması, v2 ana koda birleştirilmediği için yapılmamıştır. Hp1 ve Hp4 karşılanmış, Hp2 yalnız doğruluk bakımından sınanabilmiştir. Hp3 kısmen karşılanmıştır: seviye kaymalarında LSTM-Autoencoder z-skoru ve Isolation Forest'tan yüksek duyarlılık vermiş, desen anomalilerinde ise iki derin yöntem de z-skorunun gerisinde kalmıştır.

**Tablo 17.** Hipotezlerin ve hedeflerin durumu.

| Kod | Hipotez / hedef | Gerçekleşen (test) | Durum | Kanıt |
|---|---|---|---|---|
| H1 | Sızıntısız, testlerle doğrulanmış veri hattı | Kronolojik ve bina bölmesi, yalnız eğitimde uydurma, nedensellik testleri (Bölüm 4.2) | Karşılandı | `tests/`, `docs/final_test_protokolu.md` |
| H2 | En iyi modelin test RMSE'si SN168'den en az %10<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H2 --> düşük | F13-ens RMSE'si SN168'den %24,8<!-- kaynak: results/tables/final_forecast_val_vs_test.csv (1 − F13-ens test RMSE / SN168 test RMSE, betikle) --> düşük | Karşılandı | `results/tables/final_forecast_val_vs_test.csv` |
| H3 | Olay F1 ≥ 0,70<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H3 -->; derin yöntemin PR-AUC'si referanslardan yüksek | Olay F1 0,384<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->. PR-AUC: A3 0,241<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->, A0 0,148<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->, A1 0,316<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->, A2 0,329<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv --> (çevrimdışı) | **Karşılanmadı** (PR-AUC kısmı kısmen) | `results/tables/final_anomaly_val_vs_test.csv` |
| H4 | Hata analizi ve çalışan demo; A3 ile v2 karşılaştırmasının uygulama ve deney betiğinde aynı kuralı kullandığının doğrulanması | Enjeksiyonsuz testte en yüksek skorlu olaylar, alt tür ve parça bileşimi analizi; Streamlit demo. A3–v2 kural tutarlılığı doğrulanmadı | Kısmen (v2 ana koda birleştirilmedi) | `results/tables/anomaly_test_top_events_clean.csv`, `app/` |
| Hp1 | LSTM ve GRU test RMSE'si SN168 ve Ridge'den düşük | RMSE (kW): LSTM 0,581<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->, GRU 0,581<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->, SN168 0,795<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->, Ridge 0,612<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->. Ek bilgi, MAE: LSTM 0,413<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->, GRU 0,417<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->, SN168 0,549<!-- kaynak: results/tables/final_forecast_val_vs_test.csv -->, Ridge 0,467<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> | Karşılandı | `results/tables/final_forecast_val_vs_test.csv` |
| Hp2 | GRU benzer doğruluğu daha az parametre ve sürede verir | MAE benzer; parametre GRU 42.072<!-- kaynak: models/F6-C_best.pt (state_dict parametre sayısı, betikle) -->, LSTM 206.360<!-- kaynak: models/F5-opt_best.pt (state_dict parametre sayısı, betikle) --> (farklı yapılandırma); süre karşılaştırılamaz | Kısmen sınandı | `results/experiments.csv`, model kayıtları |
| Hp3 | Derin yöntemler seviye kayması ve desende z-skoru ve IF'den iyi | Seviye kayması duyarlılığı: A3 0,73<!-- kaynak: results/tables/anomaly_protocol_test.csv -->, A2 0,95<!-- kaynak: results/tables/anomaly_protocol_test.csv -->, A0 0,62<!-- kaynak: results/tables/anomaly_protocol_test.csv -->, A1 0,73<!-- kaynak: results/tables/anomaly_protocol_test.csv -->. Desen: A3 0,18<!-- kaynak: results/tables/anomaly_protocol_test.csv -->, A2 0,00<!-- kaynak: results/tables/anomaly_protocol_test.csv -->, A0 0,49<!-- kaynak: results/tables/anomaly_protocol_test.csv -->, A1 0,00<!-- kaynak: results/tables/anomaly_protocol_test.csv --> | Kısmen: seviye kaymasında yalnız A2 önde; desende karşılanmadı | `results/tables/anomaly_protocol_test.csv` |
| Hp4 | Şebekede ölçekten bağımsız metriklerde (MAPE, R², olay F1) hane düzeyinden daha yüksek başarı | Hane → şebeke: F13-ens MAPE* %49,4<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> → %3,24<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->, R² 0,297<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> → 0,974<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->; A3-s2s-norm olay F1 0,384<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> → 0,927<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> | Karşılandı | `results/eld/tables/hane_vs_sebeke_forecast.csv`, `hane_vs_sebeke_anomaly.csv` |
| AS5 | LEAD'de GRU, kurallardan ve ağaç modelinden iyi | Doğrulamada GRU modelleri genel PR-AUC'de en iyi modele (L5-FE full) göre gürültü sınırını aşan farkla geride; testte L2-FE full 0,768<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv -->, L1-FE full 0,819<!-- kaynak: results/lead/tables/test_summary_val_vs_test.csv --> | Desteklenmedi | `results/lead/tables/val_selection_v2.csv`, `test_summary_val_vs_test.csv` |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

## 7. Tartışma

Bu bölümdeki nedensel yorumlar, aksi belirtilmedikçe ayrıca ölçülmemiş **olası açıklamalardır**.

**Hane anomali tespiti neden hedefe ulaşmadı?** Final yöntemin olay F1 değeri doğrulamadan teste belirgin biçimde düşmüş ve 0,70<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H3 --> hedefinin altında kalmıştır. Repodaki analizler bu düşüşün iki kaynağını göstermektedir. Birincisi mevsim farkı ve sabit normalizasyondur. A3'ün standart sapma tablosu eğitim döneminin bütün mevsimlerinden hesaplanmıştır; yazın tahmin hatası küçülmektedir (F10-opt'un bir saat ilerideki MAE'si doğrulamada 0,387<!-- kaynak: results/tables/forecast_levels_val.csv -->, testte 0,339<!-- kaynak: results/tables/forecast_levels_test.csv --> kW). Yıllık ölçekle bölünen küçük yaz hataları küçük skor üretir ve kış ağırlıklı val-dev'de seçilen sabit eşik testte daha az alarm verir. İkincisi, aynı tanımla enjekte edilen anomalilerin yazın küçülmesidir. Desen anomalisi geceyi gündüz ortalamasına çektiğinden ve gündüz tüketimi testte daha düşük olduğundan (1,12<!-- kaynak: data/processed/hourly.parquet (doldurulmamış saatler, betikle), 08–20 saatleri --> kW, val-dev'de 1,58<!-- kaynak: data/processed/hourly.parquet (doldurulmamış saatler, betikle), 08–20 saatleri --> kW) desen sapması da küçülmüştür. Bu, desen duyarlılığındaki büyük düşüşle tutarlıdır (Tablo 9). Kısacası test, aynı tanımla daha zor bir görev olmuştur. Mevsime duyarlı bir normalizasyon bu etkiyi azaltabilir; protokol gereği test sonrasında denenmemiştir.

Belirsizlik de büyüktür: testte kopya başına ortalama 15,4<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv --> olay vardır ve final yöntemin seed'ler arası standart sapması 0,170'tir<!-- kaynak: results/tables/final_anomaly_val_vs_test.csv -->. Testte en iyi sonucu veren A5-mean-z, z-skoru bileşeni sayesinde mevsim farkından daha az etkilenmiş olabilir. A0 ile A3'ün testte ayırt edilememesi ise tek hanede tahminin kendisinin zor olmasıyla ilişkili olabilir: tahmin hatası büyük olduğunda artığın sinyal/gürültü oranı düşüktür.

**Şebekede sonuçlar neden çok daha yüksek?** Toplulaştırma, tek tek müşterilerin rastgele dalgalanmalarını büyük ölçüde birbirine götürmekte ve geriye düzenli günlük ve haftalık desen kalmaktadır; bu mekanizma ayrıca ölçülmemiştir. Bu, düşük toplulaştırmada hatanın belirgin biçimde arttığını bildiren çalışmayla [2] uyumludur; bu çalışmada yalnız iki uç düzey ölçülmüş, aradaki geçiş incelenmemiştir. Aynı σ tabanlı anomaliler düzgün bir seride belirgin kalmaktadır. Ancak düşüş anomalisinin mutlak tanımı (yaklaşık sıfır yük) şebekede tam kesinti anlamına geldiğinden her zaman yakalanmakta ve şebeke skorunu bir miktar yükseltmektedir. Şebekede XGBoost'un önde olması, derin modellerin ayarlarının hanede seçilmiş olmasıyla birlikte okunmalıdır; şebekedeki derin model sonuçları bir alt sınırdır.

**LEAD'de genel skor neden yüksek, davranışsal skor neden düşük?** Etiketli anomali saatlerinin büyük kısmı donmuş okuma ve veri boşluğu kenarıdır; bu olaylar basit kurallarla ve eksiklik özniteliklerle kolayca yakalanmaktadır. Genel PR-AUC ve ROC-AUC bu nedenle büyük ölçüde veri kalitesi olaylarını ölçmektedir. Davranışsal anomaliler ise az sayıda binada yoğunlaşmakta ve parçadan parçaya büyük oynaklık göstermektedir. Seed başına 40<!-- kaynak: results/lead/tables/splits.csv (bina bölmesi, seed 42; parça başına bina sayısı betikle sayıldı) --> doğrulama binası, `other` PR-AUC'deki farkları ayırt etmeye yetmemiş; doğrulamada bütün modeller, "hepsi normal" diyen taban model de dahil, en iyi modelle gürültü düzeyinde kalmıştır. Testte L1-FE full'ün final modelden belirgin biçimde iyi çıkması da bu ayırt etme gücü eksikliğiyle tutarlıdır. SHAP çıktısında davranışsal dilimde Seq2Seq artığının (L4-semi skoru) ve haftalık profil sapmasının öne çıkması, davranışsal anomalilerin "binanın olağan haftalık davranışından sapma" olarak en iyi tarif edildiğini düşündürmektedir.

**Sinir ağları ve ağaç modelleri.** Üç veri setinde de ağaç modelleri sinir ağlarıyla yarışmış ya da onları geçmiştir. Hanede sinir ağı topluluğu yalnız MAE'de öndedir. LEAD'de GRU, aynı özniteliklerle LightGBM'in gerisinde kalmış ve full topluluğunda 2<!-- kaynak: results/lead/tables/val_results.csv (L5-FE full, w_L1 = 1,0 olan seed sayısı) --> seed'de sıfır ağırlık almıştır. Bu bulgu, bina enerji tüketimi anomali verilerinde hazır yöntemleri karşılaştırıp Boosting yöntemlerinin sinir ağlarından iyi sonuç verdiğini bildiren çalışmayla [43] ve ağaç tabanlı Kaggle birincisiyle [47] uyumludur. LEAD'de GRU için yalnız 6<!-- kaynak: configs/lead.yaml deep.optuna_trials --> Optuna denemesi yapılabilmiş olması, GRU'nun yetersiz ayarlanmış olabileceğini düşündürmektedir. Buna karşılık sinir ağının en değerli katkısı dolaylı yoldan gelmiştir: Seq2Seq tahmin artığı, LEAD'de davranışsal anomaliler için en önemli öznitelik olmuş ve etiketsiz L4 bu dilimde en yüksek olay duyarlılığını vermiştir.

**Sentetik ve gerçek etiket.** Sentetik enjeksiyon, anomali türüne göre duyarlılığın ölçülmesine ve seed'lerle belirsizliğin tahmin edilmesine olanak vermiştir; ancak gerçek anomalilerin dağılımını yansıtmaz ve büyüklük tanımı sonuçları doğrudan etkiler (şebekede düşüş, hanede yaz deseni). Gerçek etiketli LEAD ise etiketlerin önemli bölümünün veri kalitesi olayı olduğunu ve davranışsal anomalilerin çok daha zor olduğunu göstermiştir. İki değerlendirme birbirini tamamlamaktadır: sentetik etiketler yöntemlerin mekanizmasını, gerçek etiketler pratikteki zorluğu ortaya koymuştur.

**Doğrulama ile test arasındaki farklar.** Üç veri setinde de doğrulama ile test arasında belirgin farklar görülmüş, ancak nedenleri farklı olmuştur: hanede mevsim, şebekede tatil günleri, LEAD'de parça bileşimi. Ortak ders, tek bir doğrulama kümesinin hem model seçiminde hem eşik aktarımında sınırlı kaldığıdır.

## 8. Sınırlılıklar ve Plandan Sapmalar

### 8.1 Sınırlılıklar

- **Tek hane ve sentetik etiket:** Hane sonuçları tek bir haneye aittir; anomali sonuçları gerçek etiket yerine kontrollü enjeksiyona dayanmaktadır.
- **Test mevsimi:** Hane test dönemi kış aylarını içermemektedir; doğrulama ve test mevsimleri farklıdır.
- **Doğrulamanın bağımsızlığı:** Hane modellerinin erken durdurmasında doğrulama kümesinin tamamı kullanılmış, gürültü kuralı val-hold sonuçları görüldükten sonra revize edilmiştir; val-hold bu nedenle tam bağımsız değildir.
- **Nedensellik:** Kısa boşluk interpolasyonu sonraki gözlemi kullanmaktadır; A2'nin skoru pencere içindeki sonraki saatleri de içermektedir.
- **Şebekede arama yok:** Şebeke sonuçları hanede seçilen ayarlarla elde edilmiştir; derin modeller için alt sınırdır.
- **LEAD:** Veri tek yılı ve ticari binaları kapsamaktadır; yalnız 3<!-- kaynak: configs/lead.yaml split.seeds --> bölme seed'i kullanılmıştır; etiketlerin bir kısmı veri kalitesi olayıdır ve bazı tepeler etiketsizdir. L4 eğitim verisinde etiketli anomaliler bulunmaktadır (kontaminasyon). L4-semi'nin doğrulama etiketleriyle erken durdurulması nedeniyle G7 içeren modellerin doğrulama değerleri hafif iyimser olabilir; test bundan etkilenmemiştir.
- **Tekrarlanabilirlik:** XGBoost çıktısı iş parçacığı sayısına bağlıdır; farklı çekirdek sayısına sahip bir makinede sonuçlar birebir tekrarlanmayabilir.

### 8.2 Plandan sapmalar

Tablo 18'de öneri formunda planlanan ile gerçekleşen arasındaki farklar verilmiştir. Öneri formunda anomali tespiti için dört aday yöntem planlanmış, ancak uygulanmamıştır: Transformer tahmini ile K-means kümelemesini birleştiren yöntem [70], tahmin artığı eşiğinin uç değer kuramına dayanan POT yöntemiyle belirlenmesi [40], nedensel bir LSTM-Autoencoder ile POT eşiği ve tahmin aralığına dayalı tespit [39]. Bunun nedeni, gerçek etiketli değerlendirmeye (LEAD) öncelik verilmesi ve hane anomali geliştirmesinin 25 Kasım 2026'da dondurulmasıdır.

**Tablo 18.** Öneri formundaki plan ile gerçekleşen arasındaki farklar.

| Konu | Planlanan | Gerçekleşen | Gerekçe |
|---|---|---|---|
| Anomali aday yöntemleri | Transformer–K-means, POT eşiği, nedensel LSTM-Autoencoder + POT, tahmin aralığı | Uygulanmadı | Gerçek etiketli değerlendirmeye (LEAD) öncelik verildi; hane anomali geliştirmesi donduruldu |
| Veri setleri | Hane ana veri | Şebeke (ELD) ve LEAD1.0 eklendi | Toplulaştırma etkisini ve gerçek etiketlerle başarıyı ölçmek |
| Pencere uzunluğu | 168<!-- kaynak: configs/config.yaml forecast.lookback (plan değeri) --> saat | 48<!-- kaynak: models/F10-opt_best.pt (forecast.lookback) --> saat | Doğrulamadaki pencere ızgarası |
| Anomali artığı | GRU tahmin artığı | Seq2Seq (F10-opt) artığı | Doğrulamada en iyi tahmin modeli; GRU anomalide kullanılmadı |
| Hane anomali seçim kuralı | Gürültü ölçütü \|ort\| ≤ std | \|ort\| ≤ 2<!-- kaynak: configs/config.yaml protocol.noise_se_multiplier -->·std/√n (revizyon 1) | İlk ölçüt seed sayısı arttıkça gevşiyordu; val-hold sonrası değişti |
| Hava durumu öznitelikleri | Ek öznitelik seti | Ana modellerde kullanılmadı | Doğrulamada katkı vermedi |
| LEAD L3 (CNN + GRU) | Eğitilecekti | Eğitilmedi; yerine öznitelik mühendisliği (L-FE) | L2 GRU'nun LightGBM'in gerisinde kaldığı görüldükten sonra davranışı betimleyen öznitelikler önceliklendirildi |
| LEAD'de LSTM-Autoencoder | Değerlendirilecekti | Kullanılmadı | Hanede olay düzeyinde yöntemlerin en zayıfıydı |
| LEAD seçim kuralı | Genel PR-AUC | `other` PR-AUC → genel PR-AUC → sinir ağı → basitlik | Proje konusu davranışsal anomali; doğrulama sonrası, test öncesi değiştirildi |
| v2 taban kanalı | Formda test sonuçlarıyla yer aldı | Ana koda birleştirilmedi; final sonuç değil | Ders dışından bir öğretim üyesinin önerisi; test sonrası yapıldı |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->

Öneri formunda, ders dışından bir öğretim üyesinin önerisiyle geliştirilen bir taban kanalı varyantının (v2) test değerlendirmesi de yer almıştır. Bu değerlendirme test sonrasında yapılmış, ana koda birleştirilmemiş ve final sonuçlara dahil edilmemiştir; bu nedenle sayıları bu raporda kullanılmamıştır. Aynı fikrin yalnız doğrulama dönemlerinde ölçülen biçimi Bölüm 6.5'te test sonrası gözlem olarak verilmiştir.

## 9. Sonuç ve Gelecek Çalışmalar

Bu çalışmada elektrik tüketimi için 24 saatlik tahmin ve anomali tespiti aynı veri hattında, sızıntısız ve tekrarlanabilir bir protokolle ele alınmıştır.

**AS1.** Kapılı tekrarlayan ağlar hane tahmininde naif ve klasik yöntemlerden daha düşük hata vermiştir. Final topluluk F13-ens testte SN168'e göre MAE'yi %26,0<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> azaltmış ve H2 hedefi RMSE'de de karşılanmıştır. Ancak güçlü bir ağaç modeli olan XGBoost, RMSE, R² ve günlük toplamda daha iyi sonuç vermiştir.

**AS2.** GRU ile LSTM testte benzer doğruluk vermiştir (0,417<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> ve 0,413<!-- kaynak: results/tables/final_forecast_val_vs_test.csv --> kW). Eğitim maliyeti, farklı pencere uzunlukları, öznitelik setleri ve cihazlar nedeniyle güvenilir biçimde karşılaştırılamamıştır.

**AS3.** Hanede tahmin artığına dayanan final yöntem testte basit z-skorundan ayırt edilememiş, 0,70<!-- kaynak: hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H3 --> olay F1 hedefi karşılanmamıştır. Eşikten bağımsız PR-AUC'de A3 ailesi z-skorundan iyi, ancak Isolation Forest ve LSTM-Autoencoder'dan düşüktür. Seviye kaymalarında LSTM-Autoencoder en yüksek duyarlılığı vermiş, desen anomalilerinde ise derin yöntemler z-skorunun gerisinde kalmıştır. Aynı yöntem şebeke düzeyinde z-skorunu açıkça geçmiştir.

**AS4.** Hanede seçilen yöntemler, ayarları değiştirilmeden şebeke yüküne uygulandığında ölçekten bağımsız bütün metriklerde daha yüksek başarı vermiştir: F13-ens'in MAPE* değeri hanede %49,4<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->, şebekede %3,24<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->; R² sırasıyla 0,297<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv --> ve 0,974<!-- kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv -->; final anomali yönteminin olay F1 değeri 0,384<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> ve 0,927<!-- kaynak: results/eld/tables/hane_vs_sebeke_anomaly.csv --> olmuştur. Hp4 karşılanmıştır; şebekede en iyi tahmin modeli ise XGBoost olmuştur.

**AS5.** Gerçek etiketli bina verisinde denetimli GRU, LightGBM'in gerisinde kalmış ve final model LightGBM olmuştur. Davranışsal anomaliler bütün modellerde düşük PR-AUC ile yakalanabilmiştir; buna karşılık tahmin artığı, bu anomaliler için en bilgilendirici sinyallerden biri olmuştur.

Çalışmanın üç ana dersi şunlardır: (1) toplulaştırma düzeyi, hem tahminin hem anomali tespitinin başarısını yöntem seçiminden daha fazla belirlemektedir; (2) kış ağırlıklı bir doğrulama döneminde seçilen sabit eşik ve yıllık normalizasyon yaza taşınamamaktadır; (3) tek bir doğrulama kümesi, özellikle 40<!-- kaynak: results/lead/tables/splits.csv (bina bölmesi, seed 42; parça başına bina sayısı betikle sayıldı) --> binalık parçalarda, modeller arasındaki önemli farkları ayırt edememektedir.

Gelecek çalışmalar için şu adımlar önerilmektedir: mevsime duyarlı normalizasyon ve eşik (ör. ay × saat); tek bölme yerine kayan başlangıçlı (rolling-origin) değerlendirme; LEAD'de model seçiminin eğitim ve doğrulama binalarında bina gruplu çapraz doğrulamayla yapılması; uygulanmayan dört aday yöntemin (Bölüm 8.2) denenmesi; nokta tahmin yerine olasılıksal tahmin; test sonrası geliştirilen A6 varyantlarının görülmemiş bir veride bağımsız olarak sınanması (ör. şebeke verisinin kullanılmayan müşterileri).

## Ekip Katkıları

Proje fikri, kapsamı ve değerlendirme tasarımı ekipçe belirlenmiştir. **Dilara YILDIRIM:** veri hazırlama, kronolojik bölme ve referans modeller; ilk demo uygulaması; literatür taraması ve kaynak doğrulama; final raporun hazırlanması ve sunum. **Şeyda ALTIN:** tahmin ve anomali modellerinin geliştirilmesi; şebeke ve LEAD deneyleri; test değerlendirmeleri; notebook'lar ve demo uygulamasının son hali. Sonuçların yorumlanması ve sözlü savunma ortak sorumluluktur. Taban kanalı (v2) fikri ve ilk uygulaması ders dışından bir öğretim üyesinin önerisidir.

## Kaynaklar

[1] P. Ma, S. Cui, M. Chen, S. Zhou, and K. Wang, "Review of Family-Level Short-Term Load Forecasting and Its Application in Household Energy Management System," *Energies*, vol. 16, no. 15, Art. no. 5809, 2023, doi: 10.3390/en16155809.
[2] A. Shaqour, T. Ono, A. Hagishima, and H. Farzaneh, "Electrical demand aggregation effects on the performance of deep learning-based short-term load forecasting of a residential building," *Energy and AI*, vol. 8, Art. no. 100141, 2022, doi: 10.1016/j.egyai.2022.100141.
[3] Y. Himeur *et al.*, "AI-big data analytics for building automation and management systems: a survey, actual challenges and future perspectives," *Artificial Intelligence Review*, vol. 56, no. 6, pp. 4929–5021, 2023, doi: 10.1007/s10462-022-10286-2.
[4] G. Hebrail and A. Berard, "Individual Household Electric Power Consumption," UCI Machine Learning Repository, 2006, doi: 10.24432/C58K54.
[5] A. Trindade, "ElectricityLoadDiagrams20112014," UCI Machine Learning Repository, 2015, doi: 10.24432/C58C86.
[6] M. Gulati and P. Arjunan, "LEAD1.0: a large-scale annotated dataset for energy anomaly detection in commercial buildings," in *Proceedings of the Thirteenth ACM International Conference on Future Energy Systems*, 2022, pp. 485–488, doi: 10.1145/3538637.3539761.
[7] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735.
[8] K. Cho *et al.*, "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation," in *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2014, pp. 1724–1734, doi: 10.3115/v1/D14-1179.
[9] J. Chung, C. Gulcehre, K. Cho, and Y. Bengio, "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling," arXiv:1412.3555, 2014, doi: 10.48550/arXiv.1412.3555.
[10] M. Abumohsen, A. Y. Owda, and M. Owda, "Electrical Load Forecasting Using LSTM, GRU, and RNN Algorithms," *Energies*, vol. 16, no. 5, Art. no. 2283, 2023, doi: 10.3390/en16052283.
[11] A. L’Heureux, K. Grolinger, and M. A. M. Capretz, "Transformer-Based Model for Electrical Load Forecasting," *Energies*, vol. 15, no. 14, Art. no. 4993, 2022, doi: 10.3390/en15144993.
[12] V. Pentsos, S. Tragoudas, J. Wibbenmeyer, and N. Khdeer, "A Hybrid LSTM-Transformer Model for Power Load Forecasting," *IEEE Transactions on Smart Grid*, vol. 16, no. 3, pp. 2624–2634, 2025, doi: 10.1109/tsg.2025.3535407.
[13] N. Mounir, H. Ouadi, and I. Jrhilifa, "Short-term electric load forecasting using an EMD-BI-LSTM approach for smart grid energy management system," *Energy and Buildings*, vol. 288, Art. no. 113022, 2023, doi: 10.1016/j.enbuild.2023.113022.
[14] K. Ullah *et al.*, "Short-Term Load Forecasting: A Comprehensive Review and Simulation Study With CNN-LSTM Hybrids Approach," *IEEE Access*, vol. 12, pp. 111858–111881, 2024, doi: 10.1109/access.2024.3440631.
[15] R. Mathumitha, P. Rathika, and K. Manimala, "Intelligent deep learning techniques for energy consumption forecasting in smart buildings: a review," *Artificial Intelligence Review*, vol. 57, no. 2, Art. no. 35, 2024, doi: 10.1007/s10462-023-10660-8.
[16] O. Rubasinghe, X. Zhang, T. K. Chau, Y. H. Chow, T. Fernando, and H. H.-C. Iu, "A Novel Sequence to Sequence Data Modelling Based CNN-LSTM Algorithm for Three Years Ahead Monthly Peak Load Forecasting," *IEEE Transactions on Power Systems*, vol. 39, no. 1, pp. 1932–1947, 2024, doi: 10.1109/tpwrs.2023.3271325.
[17] T.-Y. Kim and S.-B. Cho, "Predicting residential energy consumption using CNN-LSTM neural networks," *Energy*, vol. 182, pp. 72–81, 2019, doi: 10.1016/j.energy.2019.05.230.
[18] O. Jogunola *et al.*, "CBLSTM-AE: A Hybrid Deep Learning Framework for Predicting Energy Consumption," *Energies*, vol. 15, no. 3, Art. no. 810, 2022, doi: 10.3390/en15030810.
[19] L. Cascone, S. Sadiq, S. Ullah, S. Mirjalili, H. U. R. Siddiqui, and M. Umer, "Predicting Household Electric Power Consumption Using Multi-step Time Series with Convolutional LSTM," *Big Data Research*, vol. 31, Art. no. 100360, 2023, doi: 10.1016/j.bdr.2022.100360.
[20] R. Gonçalves, V. M. Ribeiro, and F. L. Pereira, "Variable Split Convolutional Attention: A novel Deep Learning model applied to the household electric power consumption," *Energy*, vol. 274, Art. no. 127321, 2023, doi: 10.1016/j.energy.2023.127321.
[21] E. A. Abbas, R. Alubady, A. Sahi, and M. Diykh, "A Hybrid CNN–Transformer Deep Learning Model for Household Electric Energy Consumption Forecasting," *International Journal of Energy Research*, vol. 2026, no. 1, Art. no. 3999444, 2026, doi: 10.1155/er/3999444.
[22] A. M. Qarni, I. U. Haq, A. Iqbal, and S. M. Elkhider, "MCV-PatchTST: multi-scale cross-variate patch transformers for household short-term load forecasting," *Scientific Reports*, vol. 16, no. 1, Art. no. 37378, 2026, doi: 10.1038/s41598-026-67495-w.
[23] M. F. Alsharekh, S. Habib, D. A. Dewi, W. Albattah, M. Islam, and S. Albahli, "Improving the Efficiency of Multistep Short-Term Electricity Load Forecasting via R-CNN with ML-LSTM," *Sensors*, vol. 22, no. 18, Art. no. 6913, 2022, doi: 10.3390/s22186913.
[24] A. Gasparin, S. Lukovic, and C. Alippi, "Deep learning for time series forecasting: The electric load case," *CAAI Transactions on Intelligence Technology*, vol. 7, no. 1, pp. 1–25, 2022, doi: 10.1049/cit2.12060.
[25] D. G. da Silva and A. A. d. M. Meneses, "Comparing Long Short-Term Memory (LSTM) and bidirectional LSTM deep neural networks for power consumption prediction," *Energy Reports*, vol. 10, pp. 3315–3334, 2023, doi: 10.1016/j.egyr.2023.09.175.
[26] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.
[27] G. Ke *et al.*, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems*, 2017. [Online]. Available: https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html (Erişim: 2026-11-28)
[28] X. Yao, X. Fu, and C. Zong, "Short-Term Load Forecasting Method Based on Feature Preference Strategy and LightGBM-XGboost," *IEEE Access*, vol. 10, pp. 75257–75268, 2022, doi: 10.1109/access.2022.3192011.
[29] L. Semmelmann, S. Henni, and C. Weinhardt, "Load forecasting for energy communities: a novel LSTM-XGBoost hybrid model based on smart meter data," *Energy Informatics*, vol. 5, no. S1, Art. no. 24, 2022, doi: 10.1186/s42162-022-00212-9.
[30] J. Moon, S. Rho, and S. W. Baik, "Toward explainable electrical load forecasting of buildings: A comparative study of tree-based ensemble methods with Shapley values," *Sustainable Energy Technologies and Assessments*, vol. 54, Art. no. 102888, 2022, doi: 10.1016/j.seta.2022.102888.
[31] A. Zeng, M. Chen, L. Zhang, and Q. Xu, "Are Transformers Effective for Time Series Forecasting?," *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 37, no. 9, pp. 11121–11128, 2023, doi: 10.1609/aaai.v37i9.26317.
[32] Z. Zamanzadeh Darban, G. I. Webb, S. Pan, C. Aggarwal, and M. Salehi, "Deep Learning for Time Series Anomaly Detection: A Survey," *ACM Computing Surveys*, vol. 57, no. 1, pp. 1–42, 2025, doi: 10.1145/3691338.
[33] P. Malhotra, L. Vig, G. Shroff, and P. Agarwal, "Long short term memory networks for anomaly detection in time series," in *Proc. ESANN*, 2015. [Online]. Available: https://www.esann.org/sites/default/files/proceedings/legacy/es2015-56.pdf (Erişim: 2026-11-28)
[34] K. Hundman, V. Constantinou, C. Laporte, I. Colwell, and T. Soderstrom, "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding," in *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery &amp; Data Mining*, 2018, pp. 387–395, doi: 10.1145/3219819.3219845.
[35] P. Malhotra, A. Ramakrishnan, G. Anand, L. Vig, P. Agarwal, and G. Shroff, "LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection," arXiv:1607.00148, 2016, doi: 10.48550/arXiv.1607.00148.
[36] Y. Wei, J. Jang-Jaccard, W. Xu, F. Sabrina, S. Camtepe, and M. Boulic, "LSTM-Autoencoder-Based Anomaly Detection for Indoor Air Quality Time-Series Data," *IEEE Sensors Journal*, vol. 23, no. 4, pp. 3787–3800, 2023, doi: 10.1109/jsen.2022.3230361.
[37] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," in *2008 Eighth IEEE International Conference on Data Mining*, 2008, pp. 413–422, doi: 10.1109/ICDM.2008.17.
[38] H. Xu, G. Pang, Y. Wang, and Y. Wang, "Deep Isolation Forest for Anomaly Detection," *IEEE Transactions on Knowledge and Data Engineering*, vol. 35, no. 12, pp. 12591–12604, 2023, doi: 10.1109/tkde.2023.3270293.
[39] T. Mathonsi and T. L. v. Zyl, "Multivariate anomaly detection based on prediction intervals constructed using deep learning," *Neural Computing and Applications*, vol. 37, no. 2, pp. 707–721, 2025, doi: 10.1007/s00521-021-06697-x.
[40] K. Kea, Y. Han, and T.-K. Kim, "Enhancing anomaly detection in distributed power systems using autoencoder-based federated learning," *PLOS ONE*, vol. 18, no. 8, Art. no. e0290337, 2023, doi: 10.1371/journal.pone.0290337.
[41] A. Copiaco *et al.*, "An innovative deep anomaly detection of building energy consumption using energy time-series images," *Engineering Applications of Artificial Intelligence*, vol. 119, Art. no. 105775, 2023, doi: 10.1016/j.engappai.2022.105775.
[42] L. Lei, B. Wu, X. Fang, L. Chen, H. Wu, and W. Liu, "A dynamic anomaly detection method of building energy consumption based on data mining technology," *Energy*, vol. 263, Art. no. 125575, 2023, doi: 10.1016/j.energy.2022.125575.
[43] H. Haddad, F. Jerbi, and I. Smaali, "Comparative Analysis of Off-the-Shelf Methods for Energy Consumption Anomaly Detection," in *2024 10th International Conference on Automation, Robotics and Applications (ICARA)*, 2024, pp. 392–396, doi: 10.1109/ICARA60736.2024.10553212.
[44] C. Miller *et al.*, "The ASHRAE Great Energy Predictor III competition: Overview and results," *Science and Technology for the Built Environment*, vol. 26, no. 10, pp. 1427–1447, 2020, doi: 10.1080/23744731.2020.1795514.
[45] C. Miller *et al.*, "The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition," *Scientific Data*, vol. 7, no. 1, Art. no. 368, 2020, doi: 10.1038/s41597-020-00712-x.
[46] M. Gulati and P. Arjunan, "Large-scale Energy Anomaly Detection (LEAD)," Kaggle Community Prediction Competition, 2022. [Online]. Available: https://www.kaggle.com/competitions/energy-anomaly-detection (Erişim: 2026-11-28)
[47] C. Fu, P. Arjunan, and C. Miller, "Trimming outliers using trees: winning solution of the large-scale energy anomaly detection (LEAD) competition," in *Proceedings of the 9th ACM International Conference on Systems for Energy-Efficient Buildings, Cities, and Transportation*, 2022, pp. 456–461, doi: 10.1145/3563357.3566147.
[48] T. Buaprakhong *et al.*, "An Integrated Framework of Feature Engineering and Machine Learning for Large-Scale Energy Anomaly Detection," *Energy Engineering*, vol. 123, no. 3, pp. 1–10, 2026, doi: 10.32604/ee.2026.069004.
[49] B. N. Cansever and M. Z. Konyar, "A clustering-based supervised approach for anomaly detection in building energy consumption," *E3S Web of Conferences*, vol. 727, Art. no. 02012, 2026, doi: 10.1051/e3sconf/202672702012.
[50] T. Abiodun and P. Olukanmi, "Performance Evaluation of Machine Learning Models for Anomaly Detection in Energy Usage Data," in *2025 33rd Southern African Universities Power Engineering Conference (SAUPEC)*, 2025, pp. 1–6, doi: 10.1109/SAUPEC65723.2025.10944339.
[51] M. Almadani, S. Atalla, Y. Himeur, H. Alkhazaleh, W. Mansoor, and A. Amira, "Context-Aware Transformer for Supervised Anomaly Detection in Smart Building Energy Consumption," in *2026 IEEE International Conference on Consumer Electronics (ICCE)*, 2026, pp. 1–5, doi: 10.1109/ICCE67443.2026.11449641.
[52] F. O. Nia, S. Salehi, and J. Peeples, "Evaluating GAN-LSTM for Smart Meter Anomaly Detection in Power Systems," arXiv:2601.09701, 2026, doi: 10.48550/arXiv.2601.09701.
[53] B. Hela, P. P. Handigol, and P. Arjunan, "Are Time Series Foundation models good for Energy Anomaly Detection?," in *Proceedings of the 16th ACM International Conference on Future and Sustainable Energy Systems*, 2025, pp. 656–665, doi: 10.1145/3679240.3734633.
[54] G. Islavath, K. K. G, A. Kumar, and P. Arjunan, "FM4EAD: Towards Training-Free Energy Anomaly Detection with Large Language Models and Time-Series Foundation Models," in *Proceedings of the 2026 ACM Sustainability Week*, 2026, pp. 433–437, doi: 10.1145/3765611.3815485.
[55] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems*, 2017. [Online]. Available: https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html (Erişim: 2026-11-28)
[56] S. M. Lundberg *et al.*, "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, 2020, doi: 10.1038/s42256-019-0138-9.
[57] Z. Chen, F. Xiao, F. Guo, and J. Yan, "Interpretable machine learning for building energy management: A state-of-the-art review," *Advances in Applied Energy*, vol. 9, Art. no. 100123, 2023, doi: 10.1016/j.adapen.2023.100123.
[58] H. Hewamalage, K. Ackermann, and C. Bergmeir, "Forecast evaluation for data scientists: common pitfalls and best practices," *Data Mining and Knowledge Discovery*, vol. 37, no. 2, pp. 788–832, 2023, doi: 10.1007/s10618-022-00894-5.
[59] F. Petropoulos *et al.*, "Forecasting: theory and practice," *International Journal of Forecasting*, vol. 38, no. 3, pp. 705–871, 2022, doi: 10.1016/j.ijforecast.2021.11.001.
[60] C. Bergmeir, R. J. Hyndman, and B. Koo, "A note on the validity of cross-validation for evaluating autoregressive time series prediction," *Computational Statistics &amp; Data Analysis*, vol. 120, pp. 70–83, 2018, doi: 10.1016/j.csda.2017.11.003.
[61] R. J. Hyndman and A. B. Koehler, "Another look at measures of forecast accuracy," *International Journal of Forecasting*, vol. 22, no. 4, pp. 679–688, 2006, doi: 10.1016/j.ijforecast.2006.03.001.
[62] S. Kim, K. Choi, H.-S. Choi, B. Lee, and S. Yoon, "Towards a Rigorous Evaluation of Time-Series Anomaly Detection," *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 36, no. 7, pp. 7194–7201, 2022, doi: 10.1609/aaai.v36i7.20680.
[63] R. Wu and E. J. Keogh, "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress," *IEEE Transactions on Knowledge and Data Engineering*, vol. 35, no. 3, pp. 2421–2429, 2023, doi: 10.1109/TKDE.2021.3112126.
[64] J. Paparrizos, Y. Kang, P. Boniol, R. S. Tsay, T. Palpanas, and M. J. Franklin, "TSB-UAD: an end-to-end benchmark suite for univariate time-series anomaly detection," *Proceedings of the VLDB Endowment*, vol. 15, no. 8, pp. 1697–1711, 2022, doi: 10.14778/3529337.3529354.
[65] J. Paparrizos, P. Boniol, T. Palpanas, R. S. Tsay, A. Elmore, and M. J. Franklin, "Volume under the surface: a new accuracy evaluation measure for time-series anomaly detection," *Proceedings of the VLDB Endowment*, vol. 15, no. 11, pp. 2774–2787, 2022, doi: 10.14778/3551793.3551830.
[66] S. Schmidl, P. Wenig, and T. Papenbrock, "Anomaly detection in time series: a comprehensive evaluation," *Proceedings of the VLDB Endowment*, vol. 15, no. 9, pp. 1779–1797, 2022, doi: 10.14778/3538598.3538602.
[67] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," arXiv:1412.6980, 2014, doi: 10.48550/arXiv.1412.6980.
[68] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A Next-generation Hyperparameter Optimization Framework," in *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery &amp; Data Mining*, 2019, pp. 2623–2631, doi: 10.1145/3292500.3330701.
[69] D. Yıldırım and Ş. Altın, "Enerji Tüketiminde Anomali Tespiti ve Kısa Vadeli Talep Tahmini," proje kaynak kodu ve deney kayıtları, GitHub, 2026. [Online]. Available: https://github.com/sseydaltin/Enerji-Tuketiminde-Anomali-Tespiti-ve-Kisa-Vadeli-Talep-Tahmini (Erişim: 2026-11-28)
[70] J. Zhang, H. Zhang, S. Ding, and X. Zhang, "Power Consumption Predicting and Anomaly Detection Based on Transformer and K-Means," *Frontiers in Energy Research*, vol. 9, Art. no. 779587, 2021, doi: 10.3389/fenrg.2021.779587.

## Ek A. Ek tablolar

Hane anomali tespitinin zor senaryosundaki sonuçlar Tablo A1'de verilmiştir. Testte bütün yöntemlerin olay F1 değerleri ana senaryodakinden düşüktür ve yöntemlerin sıralaması ana senaryodakinden farklıdır.

**Tablo A1.** Hane anomali yöntemlerinin zor senaryodaki olay F1 değerleri (val-dev ve val-hold 10, test 5 enjeksiyon seed'i ortalaması) ve test PR-AUC, ROC-AUC değerleri.

| Yöntem | val-dev olay F1 | val-hold olay F1 | test olay F1 | test PR-AUC | test ROC-AUC |
|---|---|---|---|---|---|
| A0 | 0,302 | 0,235 | 0,291 | 0,069 | 0,641 |
| A1 | 0,221 | 0,361 | 0,223 | 0,073 | 0,626 |
| A2 | 0,141 | 0,219 | 0,203 | 0,109 | 0,742 |
| A3-ens-norm | 0,299 | 0,504 | 0,306 | 0,127 | 0,729 |
| A3-s2s-hmean | 0,424 | 0,392 | 0,347 | 0,120 | 0,741 |
| A3-s2s-norm | 0,346 | 0,431 | 0,318 | 0,130 | 0,731 |
| A5-mean-z | 0,357 | 0,394 | 0,317 | 0,100 | 0,717 |
<!-- kaynak: docs/rapor/tables/T05z_hane_anomali_zor.md -->

Tablo A2'de LEAD seçim kuralının ikinci adımında kullanılan, referans model L5-FE full'e göre genel PR-AUC farkları verilmiştir (Bölüm 4.9). Bir model, ortalama farkın mutlak değeri sınırı (2·std(Δ)/√n) aşmıyorsa gürültü düzeyinde sayılır ve aday kalır.

**Tablo A2.** LEAD doğrulama: L5-FE full'e göre genel PR-AUC farkı (3 bölme seed'i; seçim kuralının ikinci adımı).

| Model | Ortalama genel PR-AUC | Ortalama fark | Sınır | Seed başına fark (en küçük … en büyük) | İkinci adımın sonucu |
|---|---|---|---|---|---|
| L5-FE full (referans) | 0,668<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | – | – | – | Aday (referans; sinir ağı sayılmadı) |
| L1-FE full | 0,667<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,001<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | 0,003<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,004<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> … 0,000<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> | Aday |
| L1-I full | 0,640<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,028<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | 0,036<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,064<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> … -0,008<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> | Aday |
| L1 behavior (final) | 0,575<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,093<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | 0,099<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,188<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> … -0,023<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> | Aday; basitlik sırasıyla seçildi |
| L2-FE full | 0,594<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,074<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | 0,023<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,090<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> … -0,051<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> | Elendi |
| L2-FE behavior | 0,516<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,152<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | 0,039<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,179<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> … -0,115<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> | Elendi |
| L2 full | 0,520<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,148<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | 0,095<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,215<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> … -0,056<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> | Elendi |
| L2 behavior | 0,499<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,169<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | 0,088<!-- kaynak: results/lead/tables/val_selection_v2.csv --> | -0,221<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> … -0,081<!-- kaynak: results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle) --> | Elendi |
<!-- kaynak: metin tablosu; sayılar hücre içi kaynak yorumlarıyla -->
