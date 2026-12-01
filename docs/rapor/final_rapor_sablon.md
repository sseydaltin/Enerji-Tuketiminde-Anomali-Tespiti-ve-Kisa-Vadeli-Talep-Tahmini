# Enerji Tüketiminde Anomali Tespiti ve Kısa Vadeli Talep Tahmini

<!-- ŞABLON: Başlık, hocaya sunulan öneri formundaki başlıktır (rapor_plani.md, açık soru 3). -->
<!-- ŞABLON: Bu dosya şablondur. Sayılar, atıflar ve şekil/tablo numaraları `python scripts/build_report_text.py` ile
     docs/rapor/final_rapor.md'ye doldurulur; final_rapor.md elle düzenlenmez. -->
<!-- Bu dosya scripts/build_report_text.py ile docs/rapor/final_rapor_sablon.md'den üretilmiştir; elle düzenlenmez. -->

**YMÜ425 – Uygulamalı Sinir Ağları · 2026–2027 Güz · Fırat Üniversitesi**
Dilara YILDIRIM (230290018) · Şeyda ALTIN (230290046)

## Özet

Bu çalışmada elektrik tüketimi için iki soru birlikte ele alınmıştır: gelecek 24 saatte ne kadar tüketim olacağı ve gözlenen tüketimin ne zaman olağandışı olduğu. Ana veri olarak bir hanenin dakikalık ölçümleri (UCI IHEPC) saatliğe indirgenmiş ve kronolojik olarak eğitim, doğrulama ve test kümelerine ayrılmıştır. Tahmin için Seq2Seq-LSTM ve LSTM'nin ağırlıklı topluluğu (F13-ens) seçilmiş; seçim yalnız doğrulama kümesinde yapılmış, test kümesi bir kez kullanılmıştır. F13-ens testte {{sayi:f13_test_mae}} kW ortalama mutlak hata vermiş ve haftalık mevsimsel naif yönteme göre hatayı %{{sayi:f13_test_sn168}} azaltmıştır. Anomali için tahmin artığının saat ve gün bağlamında normalize edildiği A3-s2s-norm yöntemi seçilmiş, gerçek etiket olmadığından kontrollü sentetik anomalilerle değerlendirilmiştir. Bu yöntemin testteki olay F1 değeri {{sayi:a3_test_f1}} olmuş, basit z-skoru ({{sayi:a0_test_f1}}) ile ayırt edilememiş ve {{sayi:hedef_h3_f1}} olan proje hedefi karşılanmamıştır. Aynı yöntemler {{sayi:eld_musteri_secilen}} müşterinin toplam yükünde (UCI ElectricityLoadDiagrams) değiştirilmeden uygulandığında tahmin hatası (MAPE* %{{sayi:eld_f13_mape}}) ve anomali olay F1 değeri ({{sayi:eld_a3_f1}}) belirgin biçimde iyileşmiştir. Gerçek etiketli bina verisinde (LEAD1.0) seçilen LightGBM modeli testte {{sayi:lead_final_roc}} ROC-AUC vermiş, ancak veri boşluğu ve donmuş sayaç dışındaki davranışsal anomalilerde PR-AUC {{sayi:lead_final_other_prauc}} düzeyinde kalmıştır. Sonuçlar, tek hanede hem tahminin hem de anomali tespitinin toplulaştırılmış yüke göre çok daha zor olduğunu ve tek bir doğrulama kümesinin model ayrımında sınırlı kaldığını göstermektedir.

**Anahtar kelimeler:** elektrik talep tahmini, anomali tespiti, LSTM, Seq2Seq, sızıntısız değerlendirme

## Abstract

This study addresses two questions on electricity consumption together: how much will be consumed in the next 24 hours, and when observed consumption is anomalous. Minute-level measurements of a single household (UCI IHEPC) were aggregated to hourly resolution and split chronologically into training, validation and test sets. A weighted ensemble of a Seq2Seq-LSTM and an LSTM (F13-ens) was selected for forecasting using the validation set only, and the test set was used once. On the test set F13-ens reached a mean absolute error of {{sayi_en:f13_test_mae}} kW and reduced the error by {{sayi_en:f13_test_sn168}}% relative to the weekly seasonal naive method. For anomaly detection, a forecast-residual score normalized by hour and day (A3-s2s-norm) was selected and evaluated with controlled synthetic anomalies, since true labels are not available. Its test event F1 was {{sayi_en:a3_test_f1}}, indistinguishable from a simple z-score ({{sayi_en:a0_test_f1}}), and the project target of {{sayi_en:hedef_h3_f1}} was not met. When the same methods were applied unchanged to the aggregate load of {{sayi_en:eld_musteri_secilen}} customers (UCI ElectricityLoadDiagrams), both the forecasting error (MAPE* {{sayi_en:eld_f13_mape}}%) and the anomaly event F1 ({{sayi_en:eld_a3_f1}}) improved markedly. On real labelled building data (LEAD1.0), the selected LightGBM model achieved a test ROC-AUC of {{sayi_en:lead_final_roc}}, while the PR-AUC for behavioural anomalies (other than data gaps and frozen meters) stayed at {{sayi_en:lead_final_other_prauc}}. The results show that both forecasting and anomaly detection are much harder for a single household than for aggregate load, and that a single validation set has limited power to separate models.

**Keywords:** electricity demand forecasting, anomaly detection, LSTM, Seq2Seq, leakage-free evaluation

## 1. Giriş

### 1.1 Problem ve motivasyon

Elektrik şebekelerinde arz ile talebin dengelenmesi, kısa vadeli tüketimin doğru tahmin edilmesine bağlıdır. Akıllı sayaçların yaygınlaşmasıyla tahminin hane ve bina düzeyine inmesi mümkün olmuş, ancak bu düzeyde tüketimin toplulaştırılmış yüke göre çok daha oynak olduğu bildirilmiştir {{atif:YN07,YN23}}. Aynı veri, olağandışı tüketimin (arıza, unutulan cihaz, sayaç hatası, kaçak) erken fark edilmesi için de kullanılabilir {{atif:YN14}}. Bu çalışmada bu iki ihtiyaç tek bir veri hattında ele alınmıştır.

Çalışmanın iki temel sorusu şunlardır:

1. **Ne kadar tüketilecek?** Geçmiş tüketimden gelecek 24 saatin saatlik tüketimi tahmin edilmiştir.
2. **Ne olağandışı?** Gözlenen tüketimin, tahmin edilen ya da olağan davranıştan anlamlı biçimde sapıp sapmadığı belirlenmiştir.

İki soru birbirine bağlıdır: iyi bir tahmin modeli, gözlem ile tahmin arasındaki farkın (tahmin artığının) anomali skoru olarak kullanılmasına olanak verir. Bu bağ, final anomali yönteminin temelini oluşturmaktadır.

### 1.2 Kapsam ve veri setleri

Ana veri seti tek bir haneye ait UCI Individual Household Electric Power Consumption (IHEPC) verisidir {{atif:LT1}}. Yöntemlerin toplulaştırma düzeyine duyarlılığını görmek için aynı yöntemler, ayarları değiştirilmeden, UCI ElectricityLoadDiagrams20112014 verisindeki {{sayi:eld_musteri_secilen}} müşterinin toplam yüküne uygulanmıştır {{atif:LT2}}. Hane verisinde gerçek anomali etiketi bulunmadığı için anomali yöntemleri kontrollü sentetik anomalilerle değerlendirilmiştir. Gerçek etiketlerle sınama yapabilmek için elle etiketlenmiş bina anomalileri içeren LEAD1.0 veri seti ek doğrulama olarak projeye eklenmiştir {{atif:LD1}}.

### 1.3 Araştırma soruları, hipotezler ve hedefler

Proje planında tanımlanan araştırma soruları (AS) ve hipotezler (Hp) aşağıda verilmiştir; AS5, LEAD verisi eklenirken protokolde tanımlanmıştır. Hedeflerdeki sayılar **hedeftir**; gerçekleşip gerçekleşmedikleri Sonuçlar bölümünde ayrıca değerlendirilmiştir.

- **AS1.** Kapılı tekrarlayan ağlar (LSTM, GRU), hane düzeyi saatlik tüketimin 24 saatlik tahmininde mevsimsel naif ve klasik regresyon yöntemlerinden daha düşük hata üretir mi? **Hp1:** LSTM ve GRU, test RMSE'sinde haftalık mevsimsel naif yöntemden (Seasonal Naive 168) ve Ridge regresyondan daha düşük hata verir.
- **AS2.** LSTM ile GRU arasında doğruluk ve eğitim maliyeti bakımından anlamlı bir fark var mıdır? **Hp2:** GRU benzer doğruluğu daha az parametre ve daha kısa sürede sağlar.
- **AS3.** Yeniden yapılandırma tabanlı LSTM-Autoencoder ve tahmin artığı dedektörü, istatistiksel ve klasik makine öğrenmesi yöntemlerinden daha iyi anomali tespiti yapar mı? **Hp3:** Derin yöntemler, özellikle seviye kayması ve desen anomalilerinde z-skoru ve Isolation Forest'tan daha yüksek başarı verir.
- **AS4.** Hane düzeyinde seçilen tahmin ve anomali yöntemleri, toplulaştırılmış şebeke yükünde nasıl davranır? **Hp4:** Toplulaştırma bireysel dalgalanmaları azalttığı için aynı yöntemler şebeke düzeyinde, ölçekten bağımsız metriklerde (MAPE, R², olay F1) hane düzeyine göre daha yüksek başarı gösterir.
- **AS5 (LEAD).** Gerçek etiketli bina verisinde denetimli bir sinir ağı (GRU), basit kurallardan ve ağaç modelinden daha iyi midir; davranışsal anomaliler ne ölçüde yakalanabilir?

Öneri formundaki hedefler şunlardır: **H1** sızıntısız, testlerle doğrulanmış bir veri hattı; **H2** en iyi tahmin modelinin test RMSE'sinin haftalık mevsimsel naif yönteme göre en az %{{sayi:hedef_h2_rmse}} düşük olması; **H3** anomali tespitinde olay F1 ≥ {{sayi:hedef_h3_f1}} ve derin yöntemlerin PR-AUC'sinin referanslardan yüksek olması; **H4** hata analizi ve çalışan bir demo uygulaması.

### 1.4 Raporun düzeni

Bölüm 2'de ilgili literatür ve değerlendirme tuzakları özetlenmiştir. Bölüm 3'te veri setleri, keşifsel analiz bulguları ve bölme stratejileri verilmiştir. Bölüm 4'te ön işleme, sızıntı önlemleri, sinir ağı mimarileri ve diğer yöntemler; Bölüm 5'te deney düzeni ve metrikler anlatılmıştır. Bölüm 6'da sonuçlar, Bölüm 7'de tartışma, Bölüm 8'de sınırlılıklar ve plandan sapmalar, Bölüm 9'da sonuç ve gelecek çalışmalar yer almaktadır. Sistemin genel akışı {{sekil:G01}}'de gösterilmiştir.

{{sekil_ekle:G01|Sistem akışı: üç veri seti için ortak yöntem hattı (ön işleme → bölme → model → çıktı).}}

## 2. Literatür Taraması

Literatür taraması ağırlıklı olarak 2022–2026 yayınlarına dayandırılmıştır. Daha eski kaynaklar yalnızca kullanılan yöntemlerin ya da veri setlerinin özgün kaynakları olarak anılmıştır. Literatürdeki sayısal sonuçlar farklı veri, çözünürlük, ufuk, bölme ve metriklerle elde edildiği için bu çalışmanın sonuçlarıyla doğrudan karşılaştırılmamıştır.

### 2.1 Kısa vadeli talep tahmini

Tekrarlayan sinir ağlarında uzun bağımlılıkların öğrenilmesi, LSTM'nin kapı yapısıyla mümkün hâle gelmiştir {{atif:LT49}}. GRU ve kodlayıcı–çözücü (Seq2Seq) mimarisi daha sonra önerilmiş {{atif:LT50}}, GRU'nun LSTM ile benzer başarı verdiği gösterilmiştir {{atif:TA07}}. Güncel yük tahmini çalışmalarında LSTM, GRU ve basit RNN karşılaştırılmış {{atif:YN01}}, Transformer tabanlı modeller {{atif:YN02,YN21}} ve ayrıştırma ile birleştirilmiş çift yönlü LSTM'ler {{atif:YN22}} önerilmiştir. Kısa vadeli yük tahmini yöntemlerinin kapsamlı derlemeleri {{atif:YN03,YN18}} ve hane düzeyi tahmine özgü bir derleme {{atif:YN07}} de bulunmaktadır. Kodlayıcı–çözücü yapılı CNN-LSTM mimarisinin yük verisinde kullanımına bir örnek {{atif:YN04}}'da verilmiştir; bu çalışma uzun vadeli aylık tepe yükü tahmin ettiği için burada yalnızca mimari örneği olarak anılmıştır.

IHEPC verisi üzerinde de çok sayıda derin model önerilmiştir: CNN-LSTM {{atif:LT5}}, CNN ile otokodlayıcı-BiLSTM birleşimi {{atif:LT23}}, ConvLSTM {{atif:LT24}}, nedensel dolgulu evrişimli dikkat {{atif:LT26}}, CNN–Transformer {{atif:LT31}} ve çok ölçekli PatchTST {{atif:LT30}}. Bu çalışmaların önemli bir kısmı yalnızca bir adım ileri tahmin yapmakta ya da normalize ölçekte hata bildirmektedir; aynı veride bildirilen hatalar arasında büyük farklar bulunmaktadır {{atif:LT21}}. Bu çalışmaya protokol bakımından en yakın çalışma, aynı veride gün öncesi tahmini kronolojik test kümesiyle değerlendiren çalışmadır {{atif:LT14}}. LSTM ile çift yönlü LSTM arasındaki farkın istatistiksel testle sınanması {{atif:LT25}}, model farklarının yorumlanmasında örnek alınmıştır.

Ağaç tabanlı modeller güçlü referanslardır. XGBoost {{atif:TA01}} ve LightGBM {{atif:TA02}} yük tahmininde öznitelik seçimiyle birlikte {{atif:YN06}}, LSTM ile hibrit olarak {{atif:FO6}} ve Shapley değerleriyle açıklanarak {{atif:YN05}} kullanılmıştır. Uzun ufuklu tahminde çok basit doğrusal modellerin Transformer modelleriyle yarışabildiği gösterilmiştir {{atif:LT47}}; bu bulgu, bu çalışmada Ridge ve XGBoost'un referans olarak tutulmasının gerekçelerinden biridir. Toplulaştırma düzeyinin tahmin başarısına etkisi 479<!-- kaynak: literatür değeri, Shaqour vd. 2022 (docs/rapor/literatur_ozetleri.md, YN23) --> konutluk bir veride beş düzeyde incelenmiş ve düşük toplulaştırmada hatanın belirgin biçimde arttığı bildirilmiştir {{atif:YN23}}.

### 2.2 Zaman serisi anomali tespiti

Zaman serisi anomali tespitindeki derin öğrenme yöntemleri, tahmin tabanlı ve yeniden yapılandırma tabanlı yaklaşımlar olarak sınıflandırılmaktadır {{atif:YN09}}. Tahmin tabanlı yaklaşımda LSTM'nin tahmin hatası anomali skoru olarak kullanılmış {{atif:TA08,LT53}}; yeniden yapılandırma tabanlı yaklaşımda LSTM kodlayıcı–çözücü normal davranışı yeniden kurmayı öğrenmiştir {{atif:TA09}}. LSTM-Autoencoder yakın zamanda iç ortam hava kalitesi gibi farklı alanlarda da uygulanmıştır {{atif:YN13}}. Isolation Forest, normal örneklerin profilini çıkarmak yerine anomalileri yalıtarak çalışan klasik bir yöntemdir {{atif:LT52}}; eksen paralel bölmeden kaynaklanan sınırlılıkları için derin bir uzantısı önerilmiştir {{atif:YN12}}. Tahmin aralığının dışına çıkmaya dayalı anomali tespiti, IHEPC verisini de içeren bir çalışmada incelenmiştir {{atif:LT35}}. Otokodlayıcı ile federe öğrenmeyi birleştiren bir çalışmada ise eşik, uç değer kuramına dayanan POT yöntemiyle belirlenmiştir {{atif:LT34}}.

### 2.3 Bina enerji anomali tespiti ve LEAD

Bina enerji yönetiminde yapay zekâ ve büyük veri analitiğinin kullanımı geniş biçimde derlenmiştir {{atif:YN14}}. Bina enerji tüketiminde anomali tespiti için zaman serisini görüntüye dönüştüren derin yöntemler {{atif:YN15}} ve kümelemeyi denetimli öğrenmeyle birleştiren yarı denetimli yöntemler {{atif:YN16}} önerilmiştir. Bina enerji tüketimi anomali verilerinde hazır yöntemleri karşılaştıran bir çalışmada Bagging ve Boosting yöntemlerinin sinir ağlarından daha iyi sonuç verdiği bildirilmiştir {{atif:LD13}}. Gerçek etiketli kıyas verisinin azlığı, LEAD1.0 veri setinin yayımlanmasıyla kısmen giderilmiştir: ASHRAE Great Energy Predictor III yarışmasının {{atif:LD6}} ve Building Data Genome 2 verisinin {{atif:LD7}} bir yıllık sayaç serileri elle etiketlenmiştir {{atif:LD1}}. Aynı veriyle düzenlenen Kaggle yarışmasının {{atif:LD3}} birinci çözümü ağaç tabanlı denetimli bir sınıflandırıcıdır ve görülmemiş binalarda {{sayi:lit_kaggle_roc}} ROC-AUC bildirmiştir {{atif:LD2}}.

LEAD üzerinde yapılan güncel çalışmalarda öznitelik mühendisliği ile ağaç ve sinir ağı modellerinin topluluğu {{atif:YN19}}, binaları kümeleyerek ayrı modeller kurma {{atif:LD9}}, farklı denetimli sınıflandırıcıların karşılaştırılması {{atif:LD8}}, bina bağlamını kullanan Transformer {{atif:LD10}}, GAN-LSTM {{atif:LD11}} ve zaman serisi temel modelleri ile büyük dil modelleri {{atif:LD5,LD12}} denenmiştir. Bu çalışmaların bölme yöntemi, nedensellik kısıtı ve metrikleri birbirinden farklıdır; {{atif:LD11}} hakem sürecinden geçmemiş bir ön baskıdır. Model kararlarının açıklanmasında Shapley değerlerine dayanan SHAP yöntemi {{atif:TA03,TA04}} ve bina enerji yönetiminde yorumlanabilir makine öğrenmesi derlemesi {{atif:YN17}} yol gösterici olmuştur.

### 2.4 Değerlendirme yöntemleri ve tuzaklar

Tahmin değerlendirmesinde sık yapılan hatalar arasında uygunsuz bölme, normalize ölçekte hata bildirme ve naif referans yöntemin kullanılmaması sayılmaktadır {{atif:LT41,YN08}}. Zaman serisinde çapraz doğrulamanın geçerliliği koşula bağlıdır {{atif:LT43}}; bu nedenle bu çalışmada kronolojik bölme ve test kümesinin tek kullanımı esas alınmıştır. Sıfıra yakın gerçek değerlerde MAPE'nin bozulduğu bilinmektedir {{atif:LT44}}. Anomali tespitinde yaygın "point adjustment" değerlendirmesinin performansı abarttığı ve rastgele bir skoru bile iyi gösterebildiği gösterilmiştir {{atif:LT45}}. Yaygın kıyas veri setlerindeki anomalilerin önemli bir kısmının çok basit kurallarla bulunabildiği ve bunun ilerleme yanılsaması yarattığı da savunulmuştur {{atif:LT46,YN10}}. Aralık biçimindeki anomaliler için eşikten bağımsız yeni ölçüler önerilmiş {{atif:YN11}} ve anomali tespit algoritmaları geniş bir kıyas üzerinde sistematik olarak karşılaştırılmıştır {{atif:FO4}}.

### 2.5 Literatürdeki boşluk ve çalışmanın konumu

{{tablo:@bosluk}}'te literatürde sık görülen eksiklikler ve bu çalışmada bunlara karşı alınan önlemler özetlenmiştir. Burada "ilk kez" türünden bir iddiada bulunulmamış; katkı, bilinen yöntemlerin sızıntısız ve tekrarlanabilir bir protokolle tek veri hattında birleştirilmesi ve sınırlarının açıkça raporlanması olarak tanımlanmıştır.

{{tablo_ekle:@bosluk|Literatürde sık görülen eksiklikler ve bu çalışmadaki karşılıkları.}}

## 3. Veri Setleri

### 3.1 Hane verisi (UCI IHEPC)

IHEPC verisi Fransa'da tek bir hanenin Aralık 2006 – Kasım 2010 arasındaki dakikalık ölçümlerini içermektedir {{atif:LT1}}. Ham veri {{sayi:hane_ham_satir}} satırdan oluşmakta, dakikaların %{{sayi:hane_eksik_dk_yuzde}}'si eksik bulunmaktadır. Ölçümler saatlik çözünürlüğe indirgendiğinde {{sayi:hane_saat}} saat elde edilmiş, bunların {{sayi:hane_doldurulan}}'si eksik veri nedeniyle doldurulmuştur (doldurma kuralı Bölüm 4.1'de anlatılmıştır). Veri setlerinin genel özellikleri {{tablo:T01}}'de verilmiştir.

{{tablo_ekle:T01|Kullanılan üç veri setinin özeti.}}

Keşifsel analiz yalnız eğitim döneminde yapılmıştır; böylece test kümesinin hiçbir karara etkisi olmamıştır. {{sekil:G07}}'de görüldüğü gibi tüketim belirgin bir günlük ve haftalık örüntü taşımaktadır: hafta içinde sabah ve akşam tepeleri, hafta sonunda ise gün boyu daha yüksek bir düzey görülmektedir. Doldurulmamış saatlerde ortalama tüketim hafta içinde {{sayi:hafta_ici_ort}} kW, hafta sonunda {{sayi:hafta_sonu_ort}} kW'tır. Otokorelasyon 24 saatlik gecikmede {{sayi:acf_24}}, 168 saatlik gecikmede {{sayi:acf_168}} değerini almaktadır; bu tepeler günlük ve haftalık döngüleri doğrulamakta ve Seasonal Naive 24 ile 168 referanslarının gerekçesini oluşturmaktadır. Alt sayaçlar toplam aktif enerjinin ancak bir bölümünü ölçmektedir: eğitim döneminde enerjinin %{{sayi:diger_pay}}'si hiçbir alt sayaçla ölçülmemiş, alt sayaç 3'ün (su ısıtıcı ve klima) payı %{{sayi:sub3_pay}}, alt sayaç 1 ve 2'nin payları sırasıyla %{{sayi:sub1_pay}} ve %{{sayi:sub2_pay}} olmuştur. Toplam güç ile akım arasındaki korelasyon {{sayi:intensity_corr}} olduğundan akım, hedefle neredeyse aynı bilgiyi taşıdığı için öznitelik olarak kullanılmamıştır.

{{sekil_ekle:G07|Hane tüketiminin günlük ve haftalık örüntüsü (yalnız eğitim dönemi): (a) saat × haftanın günü ortalaması, (b) hafta içi ve hafta sonu günlük profili.}}

### 3.2 Şebeke verisi (UCI ElectricityLoadDiagrams20112014)

Şebeke verisi Portekiz'de {{sayi:eld_musteri_toplam}} müşterinin 15 dakikalık tüketimini içermektedir {{atif:LT2}}. Bazı müşterilerin ölçümleri dönemin ortasında başladığı için başlangıç öncesi sıfır değerleri toplama katılmasın diye, 2012 başında aktif olan {{sayi:eld_musteri_secilen}} müşterinin toplamı saatlik şebeke yükü olarak kullanılmıştır. Yaz saati geçişlerinden kaynaklanan {{sayi:eld_dst_gun}} günlük kayma düzeltilmiş, sonuçta {{sayi:eld_saat}} saatlik bir seri elde edilmiş ve bunun {{sayi:eld_doldurulan}} saati doldurulmuştur. Ortalama toplam yük {{sayi:eld_ort_mw}} MW'tır. {{sekil:G08}}'de hane ve şebeke serilerinden birer hafta yan yana gösterilmiştir; şebeke yükünün günlük deseni hane tüketimine göre çok daha düzenlidir.

{{sekil_ekle:G08|Üç veri setinden örnek seriler: (a) hane, bir hafta (eğitim), (b) şebeke, bir hafta (eğitim), (c) LEAD, medyan tüketime en yakın bina, 2016; etiketli saatler alt türe göre renkli.}}

### 3.3 Gerçek etiketli bina verisi (LEAD1.0)

LEAD1.0, ASHRAE Great Energy Predictor III verisinden türetilmiş ve ticari binaların saatlik elektrik sayaç okumalarına elle anomali etiketi konmuş bir veri setidir {{atif:LD1,LD6,LD7}}. Bu çalışmada Kaggle yarışmasının etiketli eğitim dosyası kullanılmıştır {{atif:LD3}}. Ham {{sayi:lead_ham_satir}} satırdan yalnızca tüketim değeri eksik olan satırlar çıkarılmış ve {{sayi:lead_bina}} binaya ait {{sayi:lead_temiz_satir}} satır kalmıştır; eksik saatler doldurulmamış, zaman ızgarasında boşluk olarak bırakılmıştır. Saatlerin %{{sayi:lead_anomali_yuzde}}'si anomali olarak etiketlidir; {{sayi:lead_olay}} anomali olayının %{{sayi:lead_tek_saat_yuzde}}'si tek saatliktir. Binalar {{sayi:lead_site}} farklı siteye dağılmaktadır.

Etiketlerin önemli bir kısmının veri kalitesi olaylarına karşılık geldiği görülmüştür. Bu nedenle her anomali saati değerlendirme amacıyla üç alt türe ayrılmıştır: bir önceki veya sonraki saati eksik olan **boşluk kenarı** (gap_edge), en az üç saat aynı değerde kalan **donmuş okuma** (frozen) ve geri kalan **davranışsal** anomaliler (other). Anomali saatlerinin %{{sayi:lead_pay_gap_edge}}'si boşluk kenarı, %{{sayi:lead_pay_frozen}}'si donmuş okuma ve %{{sayi:lead_pay_other}}'si davranışsaldır. Alt tür etiketleri yalnızca değerlendirmede kullanılmış, hiçbir modele girdi olarak verilmemiştir. {{sekil:G17}}'de her alt türden birer örnek gösterilmiştir. Projenin konusu olağandışı tüketim davranışı olduğu için LEAD'de birincil metrik, davranışsal alt türdeki PR-AUC olarak belirlenmiştir.

{{sekil_ekle:G17|LEAD gerçek etiketlerinin üç alt türünden birer örnek olay (çizgideki kesikler eksik saatlerdir).}}

### 3.4 Bölme stratejileri

Hane ve şebeke verileri **kronolojik** olarak bölünmüş, rastgele karıştırma yapılmamıştır ({{sekil:G09}}). Hane verisinde doğrulama dönemi ikiye ayrılmıştır: yöntem, pencere ve eşik seçimleri yalnız ilk yarıda (val-dev) yapılmış, ikinci yarı (val-hold) seçimden bağımsız bir ölçüm için ayrılmıştır. Test dönemi her veri setinde yalnızca bir kez, bütün seçimler sabitlendikten sonra kullanılmıştır. Değerlendirmede hedef penceresinde doldurulmuş saat bulunan pencereler çıkarılmış; sonuçta doğrulamada {{sayi:val_pencere}}, testte {{sayi:test_pencere}} pencere değerlendirilmiştir. Tarihler ve örnek sayıları {{tablo:T02}}'de verilmiştir.

{{sekil_ekle:G09|Hane ve şebeke verisinin kronolojik bölme çizelgesi.}}

{{tablo_ekle:T02|Kronolojik bölme: tarihler ve örnek sayıları.}}

LEAD verisinde amaç görülmemiş binalara genellemeyi ölçmek olduğu için bölme **bina bazında** yapılmıştır: her tekrarda binalar {{sayi:lead_train_bina}} eğitim, {{sayi:lead_val_bina}} doğrulama ve {{sayi:lead_test_bina}} test binası olarak ayrılmış, aynı bina iki parçada bulunmamıştır. Sonuçların bölmeye duyarlılığını görmek için bu işlem üç farklı seed ile tekrarlanmıştır ({{sekil:G10}}).

{{sekil_ekle:G10|LEAD bina bölmesi: üç seed için her binanın ait olduğu parça.}}

### 3.5 Veri setlerinin sınırlılıkları

Hane verisi tek bir haneye aittir; sonuçların başka hanelere genellenebilirliği sınırlıdır ve veride gerçek anomali etiketi yoktur. Hane test dönemi ağırlıklı olarak ilkbahar ve yaz aylarını kapsarken doğrulama dönemi sonbahar ve kışa denk gelmektedir; bu mevsim farkı sonuçların yorumunda dikkate alınmıştır. Şebeke verisinde müşteri türleri veri açıklamasında verilmemiştir. LEAD verisi yalnızca bir yılı ve ticari binaları kapsamaktadır; etiketlerin bir kısmı veri kalitesi olaylarını yansıtmakta ve bazı belirgin tepeler etiketsiz kalmaktadır.

## 4. Yöntem

### 4.1 Ön işleme ve öznitelikler

Hane verisinde dakikalık ölçümler saatlik ortalamaya indirgenmiştir; güç değerlerinin saatlik ortalaması kW cinsinden saatlik enerjiye (kWh) eşittir. Bir saatteki dakikaların %{{sayi:max_missing_pct}}'den fazlası eksikse o saat eksik sayılmıştır. En çok {{sayi:interp_max}} saatlik boşluklar iki yandaki gözlemler arasında doğrusal interpolasyonla, daha uzun boşluklar {{sayi:long_gap_lag}} saat (bir hafta) önceki aynı saatin değeriyle doldurulmuş ve bu saatler `is_imputed` bayrağıyla işaretlenmiştir. Kısa boşluk interpolasyonu boşluğun sonraki gözlemini kullandığından tümüyle nedensel değildir; bu nedenle interpolasyon her küme içinde ayrı uygulanmış, küme sınırlarına yakın boşluklar yalnız geçmişe bakan hafta-önce yöntemiyle doldurulmuştur. Doldurulmuş saat içeren hedef pencereleri eğitimde kullanılmış, ancak değerlendirme metriklerinden çıkarılmıştır.

Takvim bilgisi {{sayi:n_takvim}} öznitelikle verilmiştir: saat, haftanın günü ve ay için sinüs–kosinüs kodlaması ile hafta sonu ve Fransa resmî tatil bayrakları. Üç öznitelik seti tanımlanmıştır: **A** yalnız hedef (toplam aktif güç), **B** hedef ve takvim, **C** ise B'ye ek olarak {{sayi:n_extra}} ölçüm sütunu (üç alt sayaç, alt sayaçlarca ölçülmeyen enerji, gerilim ve reaktif güç). Akım, Bölüm 3.1'de belirtildiği gibi hedefle neredeyse aynı bilgiyi taşıdığından hiçbir sette kullanılmamıştır. Hava durumu öznitelikleriyle yapılan ek deneme Bölüm 8'de ele alınmıştır. Bütün sürekli öznitelikler `StandardScaler` ile ölçeklenmiş; ölçekleyici yalnız eğitim kümesine uydurulmuş, ölçek istatistikleri her modelin kayıt dosyasına (checkpoint) yazılmıştır. Modeller ölçekli hedefle eğitilmiş, bütün metrikler ters ölçekleme sonrası kW cinsinden hesaplanmıştır.

Tahmin pencereleri birer saat kaydırılarak oluşturulmuştur: girdi, t'den önceki L saatin öznitelikleri; hedef, t'den başlayan {{sayi:horizon}} saatin tüketimidir. Proje planında L = {{sayi:plan_lookback}} öngörülmüş, doğrulama kümesindeki pencere uzunluğu karşılaştırmasından sonra final modellerde L = {{sayi:lookback_f10_opt}} kullanılmıştır (Bölüm 4.8). Şebeke verisinde aynı adımlar uygulanmış, yalnız tatil takvimi Portekiz'e göre alınmıştır. LEAD verisinde tüketim `log1p` ile dönüştürülmüş, eksik saatler doldurulmamış ve ölçekleyiciler yalnız eğitim binalarına uydurulmuştur.

### 4.2 Veri sızıntısına karşı önlemler

Zaman serisinde geleceğe ait bilginin eğitime ya da seçime karışması sonuçları sistematik olarak iyimser gösterir {{atif:LT41,LT43}}. Bu nedenle aşağıdaki önlemler alınmış ve çoğu birim testiyle (pytest) güvenceye bağlanmıştır:

- Bütün bölmeler kronolojiktir (LEAD'de bina bazında); kümelerin zaman aralıkları ya da bina listeleri kesişmez.
- Ölçekleyiciler, Isolation Forest, otokodlayıcı ve tahmin modelleri yalnız eğitim verisiyle uydurulmuştur; doğrulama ve teste yalnız dönüşüm uygulanmıştır.
- Bir pencerenin girdisi önceki kümenin son saatlerini kullanabilir (geçmiş bilgi), ancak hedefi küme sınırını aşamaz.
- Sentetik anomaliler ham kW değerlerine, verinin ayrı kopyalarında eklenmiş; özgün veri değiştirilmemiştir.
- Merkezli hareketli ortalama, geriye doğru doldurma ve geleceğe bakan öznitelik kullanılmamıştır. LEAD'de yalnız döngüsel takvim kullanılmış, mutlak tarih (yılın günü, zaman damgası) bir testle yasaklanmıştır. Tek yıllık veride mutlak tarih, birçok binada aynı saatte başlayan veri olaylarının ezberlenmesine izin verebileceği için bu kısıt konmuştur.
- Literatür kıyası için geleceğe bakan özniteliklerle kurulan tek LEAD satırı (L1-OFF) ayrı bir sütun listesinde tutulmuş, hiçbir nedensel modele girmediği testle denetlenmiş ve seçime katılmamıştır.

Önceden bilinen ve kabul edilen iki sınır vardır. Birincisi, kısa boşluk interpolasyonunun sonraki gözlemi kullanmasıdır; etkisi birkaç doldurulmuş girdi saatiyle sınırlıdır ve doldurulmuş hedefler zaten değerlendirme dışındadır. İkincisi, hane tahmin modellerinin ve LSTM-Autoencoder'ın erken durdurmasında doğrulama kümesinin tamamının kullanılmasıdır; ağırlıklar doğrulama verisiyle güncellenmemiş, ancak epoch seçimi bu veriye bağlı kalmıştır. Bu nedenle val-hold dönemi bu modeller için tam bağımsız değildir; test kümesi bu sorunu taşımamaktadır.

### 4.3 Sinir ağı mimarileri

Tahmin modellerinin temelinde kapılı tekrarlayan ağlar bulunmaktadır. LSTM hücresi her adımda unutma, giriş ve çıkış kapılarıyla hücre durumunu günceller: fₜ = σ(W_f[hₜ₋₁, xₜ] + b_f), iₜ = σ(W_i[hₜ₋₁, xₜ] + b_i), oₜ = σ(W_o[hₜ₋₁, xₜ] + b_o), cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ tanh(W_c[hₜ₋₁, xₜ] + b_c), hₜ = oₜ ⊙ tanh(cₜ) {{atif:LT49}}. GRU, ayrı bir hücre durumu tutmadan güncelleme (zₜ) ve sıfırlama (rₜ) kapılarıyla gizli durumu doğrudan günceller: hₜ = (1 − zₜ) ⊙ hₜ₋₁ + zₜ ⊙ tanh(W[rₜ ⊙ hₜ₋₁, xₜ]). Kapı sayısı daha az olduğundan aynı gizli boyutta daha az parametre içerir {{atif:LT50,TA07}}. Aşağıda B yığın (batch) boyutunu göstermektedir. Kullanılan hiperparametreler {{tablo:T03}}'te verilmiştir.

**Seq2Seq-LSTM (F10-opt).** Kodlayıcı–çözücü yapısı {{atif:LT50}}, 24 saatlik çıktının her saatini ayrı bir çözücü adımında üretmek için seçilmiştir; benzer bir kodlayıcı–çözücü yapısı yük verisinde de kullanılmıştır {{atif:YN04}}. Kodlayıcı LSTM, [B, {{sayi:lookback_f10_opt}}, {{sayi:nfeat_f10_opt}}] boyutlu geçmiş penceresini (tüketim ve {{sayi:n_takvim}} takvim özniteliği) okur ve her biri [{{sayi:layers_f10_opt}}, B, {{sayi:hidden_f10_opt}}] boyutundaki son (h, c) durumunu çözücüye aktarır. Çözücü LSTM, her hedef saat için yalnızca o saatin önceden bilinen takvimini alır ([B, {{sayi:horizon}}, {{sayi:n_takvim}}]). Çözücü kendi önceki tahminini ya da gerçek hedefi girdi olarak almadığı için öğretmen zorlaması (teacher forcing) ve adım adım hata birikimi yoktur. Çözücünün [B, {{sayi:horizon}}, {{sayi:hidden_f10_opt}}] boyutlu çıktısı her adımda doğrusal bir katmanla tek değere indirilir ve [B, {{sayi:horizon}}] boyutlu tahmin elde edilir. Model {{sayi:param_f10_opt}} parametre içermektedir ({{sekil:G02}}).

{{sekil_ekle:G02|Seq2Seq-LSTM (F10-opt) mimarisi ve tensör boyutları.}}

**LSTM (F5-opt).** Aynı [B, {{sayi:lookback_f5_opt}}, {{sayi:nfeat_f5_opt}}] girdisi {{sayi:layers_f5_opt}} katmanlı, {{sayi:hidden_f5_opt}} gizli birimli bir LSTM'den geçirilir. Son katmanın son gizli durumu ([B, {{sayi:hidden_f5_opt}}]) tek bir doğrusal katmanla doğrudan [B, {{sayi:horizon}}] boyutlu tahmine dönüştürülür. Bu doğrudan çok çıktılı yapı kodlayıcı–çözücüden daha basittir ve gelecek saatlerin takvimini kullanmaz. Model {{sayi:param_f5_opt}} parametre içermektedir ({{sekil:G03}}).

{{sekil_ekle:G03|LSTM (F5-opt) mimarisi ve tensör boyutları.}}

**GRU.** Hane tahmininde GRU (F6-C), LSTM ile aynı doğrudan çıktı başlığıyla kurulmuştur. Doğrulamada en iyi sonucu C öznitelik setiyle ve {{sayi:lookback_f6_c}} saatlik pencereyle verdiği için girdisi [B, {{sayi:lookback_f6_c}}, {{sayi:nfeat_f6_c}}] boyutundadır; {{sayi:layers_f6_c}} katman ve {{sayi:hidden_f6_c}} gizli birimle {{sayi:param_f6_c}} parametre içerir. LEAD'deki ana sinir ağı L2 de bir GRU sınıflandırıcıdır. Son {{sayi:lead_window}} saatin log ölçekli okuması, takvim ve (full sette) eksiklik maskesi kanalları [B, {{sayi:lead_window}}, C] boyutunda girer. Model, binalar arası ölçek farkını azaltmak için okumanın pencere medyanından farkını ek bir kanal olarak kendisi hesaplar ([B, {{sayi:lead_window}}, C + 1]); bu medyan yalnız penceredeki geçmiş saatlerden alınır. GRU'nun son gizli durumu dropout ve doğrusal katmandan geçirilerek t saatinin anomali logiti ([B]) üretilir. Sınıf dengesizliği nedeniyle kayıp, pozitif ağırlığı eğitimdeki negatif/pozitif oranına eşit olan ağırlıklı ikili çapraz entropidir ({{sekil:G04}}).

{{sekil_ekle:G04|GRU mimarileri: (a) hane tahmini (F6-C), (b) LEAD L2 sınıflandırıcısı.}}

**LSTM-Autoencoder (A2).** Yeniden yapılandırma tabanlı anomali tespiti için LSTM kodlayıcı–çözücü {{atif:TA09}} kullanılmıştır. Girdi, yalnız hedeften oluşan {{sayi:ae_window}} saatlik pencerelerdir ([B, {{sayi:ae_window}}, 1]). Kodlayıcıda ilk LSTM katmanı [B, {{sayi:ae_window}}, {{sayi:ae_hidden}}] dizisini, ikinci katman [B, {{sayi:ae_latent}}] boyutlu gizil vektörü üretir. Bu vektör her zaman adımına kopyalanarak ([B, {{sayi:ae_window}}, {{sayi:ae_latent}}]) simetrik iki katmanlı çözücüye verilir ve doğrusal katmanla [B, {{sayi:ae_window}}, 1] boyutlu yeniden yapılandırma elde edilir. Dar boğaz nedeniyle model olağan günlük deseni öğrenir; olağandışı pencereler iyi kurulamaz. Bir saat {{sayi:ae_window}} farklı pencerede yer aldığından, o saatin skoru bu pencerelerdeki karesel hatalarının ortalamasıdır. Bu pencerelerin bir kısmı o saatten sonraki saatleri de içerdiği için A2'nin skoru tümüyle nedensel değildir; A2 bu nedenle çevrimdışı bir karşılaştırma yöntemi olarak yorumlanmıştır. Model {{sayi:param_a2}} parametre içerir ve yalnız eğitim kümesinde eğitilmiştir ({{sekil:G05}}). Eğitim verisinde gerçek anomaliler bulunabileceği (kontaminasyon) bir sınırlılıktır.

{{sekil_ekle:G05|LSTM-Autoencoder (A2) mimarisi ve yeniden yapılandırma skoru.}}

**Diğer sinir ağları.** Daha basit bir sinir ağı referansı olarak çok katmanlı algılayıcı (MLP, F4) kullanılmıştır. Pencere düzleştirilerek iki gizli katmanlı ağa verilmiş, her hedef saatin önceden bilinen bilgileri (takvim ve bir hafta önceki değer) girdiye eklenmiştir ({{sayi:param_f4}} parametre). CNN-LSTM (F11) ise {{sayi:cnn_channels}} kanallı bir evrişim, ReLU ve maksimum havuzlama katmanından sonra bir LSTM ve doğrusal çıktı katmanı içerir; IHEPC üzerinde önerilen CNN-LSTM yapılarıyla {{atif:LT5}} karşılaştırma için eklenmiştir.

{{tablo_ekle:T03|Sinir ağı modellerinin hiperparametreleri (checkpoint ve yapılandırma dosyalarından).}}

Hane tahmin modelleri açık yazılmış aynı eğitim döngüsüyle eğitilmiştir: Adam eniyileyicisi {{atif:TA06}}, en çok {{sayi:max_epochs}} epoch, doğrulama MAE'sine (kW) göre {{sayi:patience}} epoch sabırlı erken durdurma, `ReduceLROnPlateau` (çarpan {{sayi:sched_factor}}, sabır {{sayi:sched_patience}}) ve normu {{sayi:grad_clip}} ile sınırlanan gradyan kırpma. En düşük doğrulama MAE'sine sahip epoch'un ağırlıkları kaydedilmiştir. A2 LSTM-Autoencoder aynı döngü ayarlarıyla (en çok {{sayi:ae_max_epochs}} epoch, sabır {{sayi:ae_patience}}) eğitilmiş, ancak erken durdurma ve model seçimi doğrulama kümesindeki yeniden yapılandırma kaybına (MSE) göre yapılmıştır. LEAD GRU sınıflandırıcıları (L2, L2-FE) ise ağırlıklı ikili çapraz entropiyle, sabit {{sayi:lead_wd}} weight decay'li Adam ve normu {{sayi:lead_grad_clip}} ile sınırlanan gradyan kırpmayla en çok {{sayi:lead_max_epochs}} epoch eğitilmiş, öğrenme oranı zamanlayıcısı kullanılmamıştır. Erken durdurma ({{sayi:lead_patience}} epoch sabır) doğrulama binalarında L2'de genel PR-AUC'ye, L2-FE'de genel ve `other` PR-AUC'nin ortalamasına göre yapılmıştır.

### 4.4 Referans ve klasik tahmin modelleri

Sinir ağlarının katkısını ölçmek için üç naif referans kullanılmıştır: Persistence (son gözlenen değer bütün ufuk boyunca tekrarlanır), Seasonal Naive 24 (dünün aynı saati) ve Seasonal Naive 168 (geçen haftanın aynı saati). Klasik makine öğrenmesi referansı Ridge regresyondur (F3-cal); hedefin {{sayi:ridge_n_lag}} gecikmesi ve son girdi saatinin takvimiyle {{sayi:horizon}} çıktılı doğrusal bir modeldir. Güçlü bir ağaç tabanlı referans olarak XGBoost {{atif:TA01}} aynı tablo yapısına {{sayi:xgb_n_lag}} gecikmeyle uygulanmış (F12-L336) ve ağaç sayısı en çok {{sayi:xgb_max_tree}} olacak biçimde doğrulama MAE'siyle erken durdurulmuştur.

Final tahmin modeli F13-ens, Seq2Seq-LSTM ile LSTM tahminlerinin ağırlıklı ortalamasıdır: ŷ = {{sayi:w_s2s}}·ŷ_F10 + {{sayi:w_lstm}}·ŷ_F5. Ağırlıklar, XGBoost'u da içeren üç üyeli bir ızgaradaki {{sayi:ens_grid_n}} birleşim arasından doğrulama MAE'siyle seçilmiş; en iyi birleşimde XGBoost'un ağırlığı {{sayi:ens_xgb_w}} çıkmıştır.

Şebeke verisinde Seasonal Naive 24 ve 168 ile Ridge, XGBoost, LSTM, Seq2Seq-LSTM ve F13-ens kullanılmıştır. Öğrenen modeller hanede seçilen hiperparametrelerle yalnız şebeke eğitim kümesinde yeniden eğitilmiş, topluluk ağırlıkları aynen alınmıştır; yeni bir arama yapılmamıştır.

### 4.5 Anomali tespit yöntemleri

**Sentetik anomali enjeksiyonu.** Hane verisinde gerçek etiket olmadığından doğrulama ve test kümelerinin kopyalarına dört tür anomali eklenmiştir: kısa ani tepe (spike), düşüş/kesinti (drop), seviye kayması (level shift) ve gece saatlerinin gündüz düzeyine çekildiği desen anomalisi. Ana senaryoda tepe ve seviye kaymasının büyüklüğü, eğitim kümesinden saat × haftanın günü için hesaplanan tüketim standart sapmasına (σ) göre verilmiştir. Böylece anomali, o saatin olağan oynaklığının dışında kalan sapma olarak tanımlanmıştır. Sabit çarpanlı ve daha küçük büyüklüklerin kullanıldığı ikinci bir "zor" senaryo da aynı eşiklerle değerlendirilmiş; sonuçları Ek A'da ({{ek_tablo:T05z}}) verilmiştir. Her kopyada saatlerin yaklaşık %{{sayi:inj_target}}'i (en çok %{{sayi:inj_max}}) etkilenmiştir. Ana senaryoda val-dev için {{sayi:seed_val_dev}}, val-hold için {{sayi:seed_val_hold}} ve test için {{sayi:seed_test}} farklı enjeksiyon seed'i kullanılmıştır. Seed'ler yalnız anomalilerin yerini ve büyüklüğünü belirler; kümelerin bağımsızlığı zaman ayrımıyla sağlanmıştır. {{sekil:G14}}'te dört anomali türü birer örnekle gösterilmiştir.

{{sekil_ekle:G14|Ana senaryodaki dört sentetik anomali türünden birer örnek.}}

**Karşılaştırılan yöntemler.** A0, her saati önceki {{sayi:z_days}} günün aynı saatleriyle karşılaştıran hareketli z-skorudur (std alt sınırı {{sayi:z_min_std}} kW). A1, son 24 saatin istatistikleri ve takvimden oluşan özniteliklere uygulanan Isolation Forest'tır {{atif:LT52}} ({{sayi:if_trees}} ağaç, ağaç başına {{sayi:if_samples}} örnek). A2, Bölüm 4.3'teki LSTM-Autoencoder'dır. A5-mean-z, A0 ile A3'ün topluluk varyantının z ölçeğindeki ortalamasıdır.

**Final yöntem: A3-s2s-norm.** Tahmin tabanlı anomali tespitinde LSTM'nin tahmin hatası anomali skoru olarak kullanılır {{atif:TA08,LT53}}. Bu çalışmada her saat t için F10-opt modeli yalnız t'den önceki {{sayi:lookback_f10_opt}} saatle bir saat ileri tahmin ŷ(t) üretir. Mutlak artık |y(t) − ŷ(t)|, günün saati ve haftanın günü hücresindeki olağan artık büyüklüğüne bölünerek normalize edilir: s(t) = |y(t) − ŷ(t)| / σ_OOF(saat, gün). Skor yalnız geçmişe bakan {{sayi:a3_w}} saatlik hareketli ortalamayla yumuşatılır ve {{sayi:a3_esik}} eşiğini aşan ardışık saatler tek bir alarm bloğu sayılır ({{sekil:G06}}).

{{sekil_ekle:G06|Final hane anomali yöntemi A3-s2s-norm'un skor akışı.}}

Normalizasyondaki σ_OOF, eğitim kümesinin son {{sayi:optuna_months}} ayında {{sayi:optuna_folds}} katlı zamansal çapraz doğrulamanın kat dışı (out-of-fold, OOF) artıklarından hesaplanmıştır. Her katta model yalnız o kattan önceki veriyle eğitilmiş, kat saatlerindeki artıklar bu modelle üretilmiştir. Bunun nedeni, bütün eğitim kümesiyle eğitilmiş modelin aynı saatlerdeki artıklarının, model bu saatleri gördüğü için olduğundan küçük çıkması ve skorları şişirmesidir. Aynı fikrin iki varyantı da karşılaştırılmıştır: F13-ens artığı (A3-ens-norm) ve 24 ufkun artıklarının ortalaması (A3-s2s-hmean).

### 4.6 LEAD modelleri

LEAD'de değerlendirme protokolü modeller eğitilmeden önce yazılmıştır. Karşılaştırılan modeller şunlardır:

- **L0 – kurallar:** her saate "normal" diyen model; önceki saat eksikse alarm veren R1; son k saat aynı değerdeyse alarm veren R2; ikisinin birleşimi R3 ve hanedeki tanımla hareketli z-skoru (A0). Etiketlerin büyük kısmı veri kalitesi olayı olduğundan bu kurallar gerekli bir alt sınırdır.
- **L1 – LightGBM** {{atif:TA02}}: geçmiş gecikmeler, gecikme farkları, takvim ve (full sette) eksiklik ve sabitlik bayraklarıyla çalışan denetimli sınıflandırıcı. **behavior** setinde eksiklik ve sabitlikle ilgili bütün öznitelikler çıkarılmıştır; amaç, modeli veri kalitesi kısayolları yerine tüketim davranışına yöneltmektir. LEAD yarışmasının birinci çözümü ağaç tabanlı olduğu için güçlü bir referans olarak seçilmiştir.
- **L2 – GRU:** Bölüm 4.3'teki sinir ağı sınıflandırıcısı (full ve behavior); ders kapsamındaki ana sinir ağıdır ve ham dizi penceresinden öznitelik çıkarmadan öğrenir.
- **L4 / L4-semi – tahmin artığı:** hanedeki F10 yapısıyla eğitim binalarında eğitilen Seq2Seq tahmin modelinin bir saat ileri mutlak hatası, binanın son {{sayi:lead_resid_hours}} saatindeki hata ölçeğine bölünür. L4 etiket kullanmaz; L4-semi'de eğitim binalarının etiketli anomali saatleri eğitim hedeflerinden çıkarılır. Amaç, hanedeki tahmin artığı fikrini gerçek etiketlerle sınamaktır.
- **L5 – topluluk:** L1 ve L2 olasılıklarının doğrulamada seçilen ağırlıkla ortalaması; GRU'nun LightGBM'e ek bilgi katıp katmadığını ölçer.
- **L-FE – öznitelik mühendisliği:** değer değişimi, kayan istatistikler, ölçekten bağımsız düzey, haftalık profil sapması, eksiklik bağlamı, bina kullanım türü ve L4-semi skoru olmak üzere yedi öznitelik grubu (G1–G7), yalnız eğitim binalarında {{sayi:lead_cv_folds}} katlı gruplu çapraz doğrulamayla ileri ablasyon yöntemiyle seçilmiştir. Seçilen setle L1-FE, L2-FE ve L5-FE kurulmuştur.
- **Isolation Forest** yalnız LEAD veri makalesindeki sonuçlarla kıyas için, **L1-OFF** ise yalnız Kaggle koşullarına yaklaşan literatür kıyası için raporlanmıştır; ikisi de seçime katılmamıştır.

L-FE aşaması, `other` alt türüne yönelik iyileştirme turu (L1-I, L2-I) ve L1-OFF, doğrulama sonuçları görüldükten **sonra**, ancak test kümesine hiç dokunulmadan protokole eklenmiştir.

### 4.7 Modellerin seçilme gerekçeleri

Her model belirli bir soruyu yanıtlamak ve belirli bir referansa karşı sınanmak için projeye alınmıştır. {{tablo:@neden}}'de hane ve şebeke modellerinin seçilme gerekçesi, yanıtladığı soru ve karşılaştırıldığı referans özetlenmiştir; LEAD modellerinin gerekçeleri Bölüm 4.6'daki listede verilmiştir.

{{tablo_ekle:@neden|Modellerin seçilme gerekçeleri, yanıtladıkları sorular ve karşılaştırıldıkları referanslar.}}

### 4.8 Hiperparametre arama

Hiperparametre seçimi iki düzeyde yapılmıştır. İlk düzeyde küçük ızgaralar doğrulama MAE'siyle karşılaştırılmıştır: Ridge düzenlileştirme katsayısı, MLP gizli katman boyutları ve {{sayi:lb_min}}, {{sayi:lb_mid}} ve {{sayi:lb_max}} saatlik pencere uzunlukları. Bu aşamada eğitim örneklerinin karıştırılması, bilinen gelecek öznitelikleri, artık hedef ve C öznitelik seti de sırayla denenmiş, her adımda bir önceki adımın en iyi ayarı korunmuştur. İkinci düzeyde doğrulamada en iyi iki model (Seq2Seq-LSTM ve LSTM) için Optuna {{atif:TA05}} ile model başına {{sayi:optuna_trials}} deneme yapılmıştır. Arama TPE örnekleyicisi ve MedianPruner ile yürütülmüş; Seq2Seq'te {{sayi:optuna_seq2seq_pruned}}, LSTM'de {{sayi:optuna_lstm_pruned}} deneme erken kesilmiştir. Doğrulama kümesine aşırı uyumu önlemek için amaç ölçütü olarak gerçek doğrulama kümesi değil, eğitim kümesinin son {{sayi:optuna_months}} ayında {{sayi:optuna_folds}} katlı genişleyen pencere çapraz doğrulamasının ortalama MAE'si kullanılmıştır. Doğrulama kümesi yalnız seçilen ayarı doğrulamak için kullanılmıştır. Denenen her yapılandırma deney kaydına ayrı satır olarak yazılmış, iyileştirme sağlamayanlar silinmemiştir; hane deney kaydı {{sayi:hane_deney_satir}} satır içermektedir.

LEAD'de LightGBM için {{sayi:lead_lgb_trials}}, GRU için hesaplama bütçesi nedeniyle {{sayi:lead_nn_trials}} Optuna denemesi yapılmıştır. Aramalar yalnız eğitim binalarında, bina gruplu {{sayi:lead_cv_folds}} katlı çapraz doğrulamayla ve PR-AUC amacıyla yürütülmüş; eğitimde bütün pozitifler ile negatiflerin %{{sayi:lead_neg_pct}}'si kullanılmıştır. GRU için deneme sayısının düşük tutulması ayarı yetersiz bırakmış olabilir; bu durum bir sınırlılık olarak kaydedilmiştir. LEAD deney kaydı {{sayi:lead_deney_satir}} satır içermektedir.

### 4.9 Seçim kuralları ve test protokolü

Bütün seçimler yalnız doğrulama verisiyle yapılmış, her veri setinde test kümesi bütün kararlar sabitlendikten sonra yalnız bir kez kullanılmıştır. Test sonuçlarına göre hiçbir seçim değiştirilmemiştir.

**Hane tahmini.** Final model, doğrulama MAE'si en düşük model olarak seçilmiştir. Tek seed ile görülen küçük farkların seed'ler arası oynaklık içinde kalabildiği görüldüğünden F10-opt, F5-opt ve F13-ens üç seed ile eğitilip değerlendirilmiştir.

**Hane anomali.** Yumuşatma penceresi ve eşik yalnız val-dev'de, ana senaryonun {{sayi:seed_val_dev}} kopyasında seçilmiştir. Eşik, kopyaların birleşik olay F1'ini en büyük yapan değer olarak {{sayi:thr_grid_n}} noktalı bir yüzdelik ızgarasında aranmıştır. Final yöntem kuralına göre val-dev'de ortalama olay F1'i en yüksek yöntem referans alınır. Referansa göre eşleştirilmiş seed farkı |ort(Δ)| ≤ {{sayi:noise_k}}·std(Δ)/√n koşulunu sağlayan yöntemler gürültü düzeyinde sayılır ve bunların arasından en basiti seçilir (basitlik sırası: A0 < A1 < A2 < A3-s2s-norm < A3-s2s-hmean < A3-ens-norm < A5-mean-z). İlk protokolde gürültü ölçütü |ort(Δ)| ≤ std(Δ) idi ve bu kurala göre A0 ({{sayi:a0_esik}} eşiğiyle) seçiliyordu. Bu ölçüt seed sayısı arttıkça gevşediği için standart hata tabanlı ölçütle değiştirilmiş (revizyon 1) ve seçim A3-s2s-norm olmuştur. Revizyon val-hold sonuçları görüldükten sonra yapıldığından val-hold seçim açısından tam bağımsız sayılmamaktadır; test kümesi bu süreçte kullanılmamıştır.

**Şebeke.** Hanede seçilen yöntemler, hiperparametreler, topluluk ağırlıkları ve anomali senaryosu aynen uygulanmış; şebeke verisinde yöntem seçimi yapılmamıştır. Yalnız yumuşatma penceresi ve anomali eşiği, hanedeki kuralla şebekenin kendi doğrulama kümesinde belirlenmiştir.

**LEAD.** Karşılaştırmalar doğrulama binalarında, {{sayi:lead_seed_n}} bölme seed'i üzerinde, aynı gürültü ölçütüyle yapılmıştır. İlk protokolde ölçüt genel PR-AUC idi; bu kurala göre L1-FE (full) seçilecekti. Doğrulama sonuçları görüldükten sonra, ancak testten önce, kural değiştirilmiştir; bu değişiklik "sonradan değiştirilen seçim kuralı" olarak kaydedilmiştir. Geçerli kural dört adımlıdır: (1) `other` PR-AUC'si en yüksek modele göre gürültü düzeyindeki modeller aday kümesini oluşturur; (2) bu küme genel PR-AUC'ye göre aynı biçimde daraltılır; (3) kalan adaylar arasında sinir ağı katkısı olan bir model varsa seçim yalnız bunlar arasından yapılır; (4) en basit model seçilir. Üçüncü adım, ders kapsamı gereği sinir ağına yalnız istatistiksel olarak ayırt edilemeyen farklarda öncelik tanır.

Final LEAD modelinin LightGBM (L1 behavior) olmasının nedeni bu kuralın işleyişidir. Birinci adımda `other` PR-AUC değerleri modelleri ayırt edememiş; ikinci adımda genel PR-AUC'ye göre yalnız L1 behavior, L1-I full, L1-FE full ve L5-FE full aday kalmıştır. L5-FE full bir GRU içerse de {{sayi:lead_seed_n}} seed'in {{sayi:lead_l5_seed_w1}} tanesinde topluluk ağırlığının tamamını LightGBM'e verdiği için protokole göre sinir ağı sayılmamış ve üçüncü adım uygulanmamıştır. Saf sinir ağı modelleri (L2, L2-FE), referansa göre seed başına eşleştirilmiş farkları gürültü sınırını aştığı için elenmiştir; eleme ortalamalarla değil eşleştirilmiş farkla yapıldığından, ortalama genel PR-AUC'si L1 behavior'dan yüksek olan L2-FE full elenmiş, farkı seed'den seed'e çok değişen L1 behavior ise gürültü düzeyinde kalmıştır (seed başına farklar Ek A, {{ek_tablo:@lead_secim}}). Kalan LightGBM modelleri arasında basitlik sırasıyla öznitelik mühendisliği içermeyen L1 behavior seçilmiştir.

## 5. Deney Düzeni ve Metrikler

### 5.1 Tahmin metrikleri

Tahmin hatası MAE, RMSE, R², MAPE* ve sMAPE ile ölçülmüştür. MAE, kW biriminde doğrudan yorumlanabildiği için ana metrik ve model seçim ölçütüdür; RMSE büyük hataları daha çok cezalandırdığı için tepe tüketim açısından ayrıca raporlanmıştır. Sıfıra yakın gerçek değerlerde MAPE aşırı büyüdüğünden {{atif:LT44}}, MAPE* yalnız gerçek değeri {{sayi:mape_min_y}} kW'tan büyük saatlerde hesaplanmış ve sMAPE ile desteklenmiştir; şebeke düzeyinde bu eşik etkisizdir. Metrikler üç düzeyde raporlanmıştır: (a) her tahminin yalnız ilk saati (h = 1), (b) 24 saatlik ufkun tamamı (ana düzey) ve (c) gece yarısı başlayan pencerelerde günlük toplam enerji (kWh). Hatanın ufka göre değişimi de incelenmiştir. Modellerin naif yönteme göre kazancı, Seasonal Naive 168'in aynı pencerelerdeki MAE'sine göre yüzde azalma olarak verilmiştir.

### 5.2 Anomali metrikleri

Hane anomali tespitinde ana metrik **olay F1**'dir. Olay, aynı türden ardışık etiketli saatlerdir. Olay duyarlılığı (recall), en az bir saati alarm alan olayların oranıdır; olay kesinliği (precision), gerçek bir anomaliyle kesişen alarm bloklarının bütün alarm bloklarına oranıdır. Bu tanım, uzun süren bir seviye kaymasının nokta düzeyindeki duyarlılığı kısa olaylara göre çok daha fazla etkilemesi ve pratikte asıl sorunun kaç olayın fark edildiği olması nedeniyle seçilmiştir. Yakalanan olayın bütün saatlerini doğru sayan "point adjustment" uygulaması rastgele bir skoru bile yüksek gösterebildiğinden {{atif:LT45}} nokta metriklerine uygulanmamıştır. Alarm blokları bir olayın içinde parçalandığında olay kesinliği şişebileceği için, her olayı bir kez sayan ek bir olay sayımlı F1 de yan tabloda raporlanmıştır.

Eşikten bağımsız ölçüler olarak ROC-AUC ve PR-AUC kullanılmıştır. Anomaliler saatlerin küçük bir bölümünü oluşturduğundan ROC-AUC, çok sayıdaki doğru negatif nedeniyle yüksek çıkabilir. PR-AUC pozitif sınıfa odaklanır ve rastgele bir skorun PR-AUC'si yaklaşık olarak pozitif oranına eşittir; bu nedenle PR-AUC her zaman bu taban değerle birlikte yorumlanmıştır. Nokta düzeyinde kesinlik, duyarlılık, F1 ve tür bazında olay duyarlılığı da raporlanmıştır.

### 5.3 LEAD metrikleri

LEAD'de metrikler genel olarak ve her alt tür (gap_edge, frozen, other) için ayrı hesaplanmıştır. Bir alt türün metriğinde pozitifler yalnız o alt türün anomali saatleri, negatifler bütün normal saatlerdir; diğer alt türlerin anomali saatleri o hesaptan çıkarılır. Kaggle ve literatürle kıyas için genel ROC-AUC, yorum için PR-AUC kullanılmış; birincil metrik `other` dilimindeki PR-AUC olarak belirlenmiştir. Eşik, her model için doğrulama binalarında nokta F1'ini en büyük yapan değerdir ve test binalarına aynen uygulanmıştır. Ayrıca olay duyarlılığı ve her test binasında ayrı hesaplanan bina bazında F1 raporlanmıştır. Olaylar ayrıca iki dilime ayrılmıştır: başka bir binada aynı saatte başlayan bir olay varsa olay **paylaşılan**, yoksa **tekil** sayılmış ve her anomali saati ait olduğu olayın dilimini almıştır. Paylaşılan olaylar çoğunlukla aynı sitedeki ortak veri olaylarına karşılık gelir. Bu ayrım yalnız doğrulama ve test parçalarının bileşimini betimlemek için kullanılmıştır (Bölüm 6.4). Behavior setindeki modellerin gap_edge ve frozen dilimlerindeki duyarlılığı, modelin eksiklik ve sabitlik kısayollarını dolaylı yoldan kullanıp kullanmadığını göstermek için ayrıca incelenmiştir.

### 5.4 Seed'ler ve belirsizlik

Üç tür seed kullanılmıştır. Model seed'leri (42, 7 ve 2026) final tahmin modellerinin başlangıç ağırlıklarını ve eğitim sırasını belirler. Enjeksiyon seed'leri sentetik anomalilerin yerini ve büyüklüğünü belirler. LEAD bölme seed'leri binaların eğitim, doğrulama ve test parçalarına dağılımını belirler. Raporda "ortalama ± değer" biçiminde verilen belirsizlikler seed'ler arası **standart sapmadır**; standart hata ya da güven aralığı değildir.

İki yöntemin farkı, aynı seed'lerdeki eşleştirilmiş farklarla değerlendirilmiştir. Δ seed başına fark olmak üzere |ort(Δ)| ≤ {{sayi:noise_k}}·std(Δ)/√n ise fark gürültü düzeyinde sayılmıştır. Bu ölçüt, ortalama farkın yaklaşık iki standart hata içinde kalmasına karşılık gelir; biçimsel bir hipotez testi değil, önceden sabitlenmiş bir karar kuralıdır.

### 5.5 Donanım ve yazılım

Deneyler Python, PyTorch, scikit-learn, XGBoost, LightGBM ve Optuna ile yürütülmüştür. Derin tahmin modellerinin final eğitimleri NVIDIA RTX 2050 GPU üzerinde (CUDA), XGBoost ve LSTM-Autoencoder eğitimleri CPU üzerinde yapılmıştır. Kayıtlı eğitim süreleri F10-opt için {{sayi:sure_f10_opt}} s, F5-opt için {{sayi:sure_f5_opt}} s, F6-C için {{sayi:sure_f6_c}} s (GPU) ve A2 için {{sayi:sure_a2}} s'dir (CPU). Bu süreler farklı pencere uzunlukları, öznitelik setleri ve erken durdurma noktalarıyla elde edildiğinden mimarilerin hızını doğrudan karşılaştırmamaktadır. XGBoost çıktısının iş parçacığı sayısına bağlı olduğu ölçülmüş, bu nedenle karşılaştırmalı koşularda iş parçacığı sayısı sabitlenmiştir. Kod, yapılandırma dosyaları ve deney kayıtları proje deposunda bulunmaktadır {{atif:FO8}}.

## 6. Sonuçlar

Bu bölümde her veri setinde doğrulama ve test sonuçları yan yana verilmiştir. Test kümeleri, Bölüm 4.9'daki bütün seçimler sabitlendikten sonra bir kez kullanılmıştır. Test sonrasında yapılan ve hiçbir seçimi değiştirmeyen gözlemler Bölüm 6.5'te ayrıca etiketlenmiştir.

Dönemlerin mevsimi sonuçların yorumunda belirleyicidir. Doldurulmamış saatlerde ortalama tüketim val-dev döneminde {{sayi:donem_val_dev_ort}} kW, val-hold döneminde {{sayi:donem_val_hold_ort}} kW, ağırlıklı olarak ilkbahar ve yazı kapsayan test döneminde ise {{sayi:donem_test_ort}} kW'tır. Gündüz saatlerinde (08–20) ortalama tüketim val-dev'de {{sayi:donem_val_dev_gunduz}} kW iken testte {{sayi:donem_test_gunduz}} kW'a düşmektedir.

### 6.1 Hane: 24 saatlik tahmin

{{tablo:T04}}'te bütün tahmin modellerinin doğrulama ve test sonuçları verilmiştir. Final model F13-ens, testte {{sayi:fc_f13_test_mae}} ± {{sayi:fc_f13_test_mae_std}} kW MAE ile bütün modeller arasında en düşük ortalama mutlak hatayı vermiştir. Haftalık mevsimsel naif yönteme (SN168) göre kazanç doğrulamada %{{sayi:fc_f13_val_sn}}, testte %{{sayi:fc_f13_test_sn}} olmuş; doğrulamadaki kazanç testte korunmuştur. Testte daha güçlü bir referans olan SN24'e göre de kazanç %{{sayi:f13_vs_sn24}} olmuştur. Bütün sinir ağları (MLP, LSTM, GRU, Seq2Seq, CNN-LSTM) ve XGBoost, Ridge ile naif yöntemlerden daha düşük hata vermiştir. {{sekil:G12}}'de modellerin doğrulama ve test MAE'leri karşılaştırılmıştır.

{{tablo_ekle:T04|Hane tahmin modellerinin doğrulama ve test sonuçları (24 saat ufuk; üç seed'li modellerde seed ortalaması).}}

{{sekil_ekle:G12|Hane tahmin modellerinin doğrulama ve test MAE değerleri.}}

Final model her metrikte birinci değildir. Testte RMSE ve R²'de en iyi model XGBoost'tur ({{sayi:fc_f12_test_rmse}} kW ve {{sayi:fc_f12_test_r2}}); F13-ens'in değerleri {{sayi:fc_f13_test_rmse}} kW ve {{sayi:fc_f13_test_r2}}'dir. Bunun **olası açıklaması**, F10-opt'un L1 kaybıyla eğitilmiş olmasıdır: L1 kaybı medyana yakın tahmin ürettiği için tepe tüketimler küçük tahmin edilir ve büyük hatalar RMSE'yi büyütür. Aynı desen doğrulamada da görülmüştür (F10-opt doğrulama RMSE'si {{sayi:fc_f10_val_rmse}} kW, derin modeller arasında en yüksek değerdir). Ayrıca doğrulamada F10-opt'un F5-opt'a göre üstünlüğü testte kaybolmuş, iki model testte aynı düzeyde kalmıştır ({{sayi:fc_f10_test_mae}} ve {{sayi:fc_f5_test_mae}} kW).

Testte bütün modellerin MAE'si doğrulamadan düşük, R²'si ise yine düşüktür. Yaz tüketimi daha düşük ve daha az oynak olduğundan mutlak hatalar küçülmekte, ancak açıklanacak varyans da azaldığı için R² düşmektedir. Bu nedenle dönemler arası MAE farkı "iyileşme" olarak okunmamış, karşılaştırmalar aynı dönemdeki SN168'e göre yapılmıştır.

{{tablo:@seviye}}'da final model ve referanslar üç düzeyde verilmiştir. Bir saat ilerideki hata, 24 saatlik ortalamadan belirgin biçimde düşüktür ve hata ufuk uzadıkça artmaktadır ({{sekil:G13}}). Günlük toplam enerjide ise en iyi model XGBoost'tur; F13-ens bu düzeyde üyesi F5-opt'un da gerisinde kalmıştır. Topluluk ağırlıkları saatlik MAE için seçildiğinden günlük toplamı optimize etmemektedir; Seq2Seq modelinin tepe saatlerdeki düşük tahmininin gün boyunca toplanarak büyümesi de etkili olabilir, ancak bu ayrıca analiz edilmemiştir.

{{tablo_ekle:@seviye|F13-ens ve seçili modellerin üç düzeydeki test sonuçları (günlük toplam kWh, diğerleri kW).}}

{{sekil_ekle:G13|Hane ve şebekede ufka göre test MAE değerleri.}}

{{sekil:G11}}'de test döneminden bir hafta için gerçek tüketim, F13-ens tahmini ve SN168 gösterilmiştir. Model günlük deseni ve gece–gündüz farkını izlemekte, ancak kısa ve yüksek tepeleri yumuşatmaktadır.

{{sekil_ekle:G11|Test döneminden bir haftada gerçek tüketim, F13-ens ve SN168 tahminleri (kayıtlı modellerle çıkarım; bu grafikten sayı alınmamıştır).}}

### 6.2 Hane: anomali tespiti

{{tablo:T05}}'te bütün yöntemlerin üç dönemdeki olay F1 değerleri ve test PR-AUC ile ROC-AUC değerleri verilmiştir; {{sekil:G15}} aynı sonuçları görselleştirmektedir. Final yöntem A3-s2s-norm'un ana senaryodaki olay F1 değeri val-dev'de {{sayi:an_val_dev_main_a3_s2s_norm_f1}}, val-hold'da {{sayi:an_val_hold_main_a3_s2s_norm_f1}}, testte ise {{sayi:an_test_main_a3_s2s_norm_f1}} ± {{sayi:an_test_main_a3_s2s_norm_f1_std}} olmuştur. **Proje hedefi olan {{sayi:hedef_h3_f1}} olay F1 değeri hiçbir dönemde ve hiçbir yöntemde karşılanmamıştır.**

{{tablo_ekle:T05|Hane anomali yöntemlerinin olay F1 değerleri (val-dev ve val-hold 10, test 5 enjeksiyon seed'i ortalaması) ve test PR-AUC, ROC-AUC değerleri.}}

{{sekil_ekle:G15|Hane anomali yöntemlerinin üç dönemdeki olay F1 değerleri; kesikli çizgi proje hedefidir (sonuç değildir).}}

Testte final yöntem basit z-skorundan (A0, {{sayi:an_test_main_a0_f1}}) ayırt edilememiştir: eşleştirilmiş olay F1 farkı {{sayi:pv_main_a3_s2s_norm_f1}} ± {{sayi:pv_main_a3_s2s_norm_f1_std}} olup A3, {{sayi:seed_test}} seed'in yalnız {{sayi:pv_main_a3_s2s_norm_f1_n}} tanesinde daha iyidir. Testte en yüksek olay F1 değerlerini, val-dev'de seçilmemiş olan A5-mean-z ({{sayi:an_test_main_a5_mean_z_f1}}) ve A3-s2s-hmean ({{sayi:an_test_main_a3_s2s_hmean_f1}}) vermiştir. Eşikten bağımsız PR-AUC'de ise A3 ailesi A0'ın açıkça üzerindedir: final yöntemin PR-AUC farkı +{{sayi:pv_main_a3_s2s_norm_prauc}} olup {{sayi:seed_test}} seed'in {{sayi:pv_main_a3_s2s_norm_prauc_n}} tanesinde pozitiftir. Buna karşılık testte en yüksek PR-AUC değerleri A2 LSTM-Autoencoder ({{sayi:an_test_main_a2_prauc}}) ve A1 Isolation Forest ({{sayi:an_test_main_a1_prauc}}) yöntemlerine aittir; final yöntemin değeri {{sayi:an_test_main_a3_s2s_norm_prauc}}'dir. Yani A3'ün sıralama gücü A0'dan iyi, ancak bu iki yöntemden düşüktür; A2'nin skorunun tümüyle nedensel olmadığı da (Bölüm 4.3) dikkate alınmalıdır.

{{tablo:@tur}}'da olay duyarlılığı anomali türüne göre verilmiştir. Final yöntemde en büyük kayıp desen anomalilerinde görülmüştür: desen duyarlılığı val-dev'de {{sayi:at_val_dev_a3_s2s_norm_pattern}} iken testte {{sayi:at_test_a3_s2s_norm_pattern}}'e düşmüştür. Final yöntem düşüş (drop) anomalilerini ise bütün dönemlerde çok az yakalamıştır.

{{tablo_ekle:@tur|Ana senaryoda anomali türüne göre olay duyarlılığı (spike / drop / seviye kayması / desen).}}

Enjeksiyon yapılmamış test verisinde final yöntemin eşiğini yalnız {{sayi:top_blok}} blok geçmiştir. Bu blokların {{sayi:top_persembe_gece}}'ü Perşembe gece yarısına denk gelmekte ve alt sayaç değerleri su ısıtıcı ya da klima kullanımını göstermektedir. Tekrarlayan bu desenin zamanlanmış bir cihaz ya da düzenli bir alışkanlık olması **olası bir açıklamadır**; gerçek etiket olmadığından bu yorumlar hipotez düzeyindedir.

### 6.3 Şebeke ve hane karşılaştırması

{{tablo:@hane_sebeke}}'de aynı yöntemlerin iki toplulaştırma düzeyindeki test sonuçları verilmiştir; MAE ölçekler arasında karşılaştırılamayacağı için MAPE*, R² ve aynı veri ile dönemdeki SN168'e göre kazanç kullanılmıştır. F13-ens'in 24 saatlik MAPE* değeri hanede %{{sayi:hs_b_24h_f13_hane_mape}}, şebekede %{{sayi:hs_b_24h_f13_sebeke_mape}}; R² ise sırasıyla {{sayi:hs_b_24h_f13_hane_r2}} ve {{sayi:hs_b_24h_f13_sebeke_r2}}'dür. Şebekede en iyi tahmin modeli XGBoost olmuştur (SN168'e göre kazanç %{{sayi:hs_b_24h_f12_sebeke_sn}}; F13-ens %{{sayi:hs_b_24h_f13_sebeke_sn}}).

{{tablo_ekle:@hane_sebeke|Aynı yöntemlerin hane ve şebeke test sonuçları (tahmin: 24 saat ufuk; anomali: ana senaryo, 5 seed).}}

Anomali tespitinde şebeke sonuçları çok daha yüksektir: final yöntemin olay F1 değeri şebekede {{sayi:hsa_a3_s2s_norm_sebeke_f1}} ± {{sayi:hsa_a3_s2s_norm_sebeke_f1_std}} olmuş ve A0'dan {{sayi:seed_test}} seed'in {{sayi:epv_a3_s2s_norm_f1_n}} tanesinde daha iyi çıkmıştır (fark +{{sayi:epv_a3_s2s_norm_f1}} ± {{sayi:epv_a3_s2s_norm_f1_std}}). Şebeke tahmininde de doğrulamadan teste bozulma görülmüştür (F13-ens MAPE* doğrulamada %{{sayi:eld_f13_val_mape}}, testte %{{sayi:hs_b_24h_f13_sebeke_mape}}). Bu bozulmanın büyük kısmı Aralık ayından, özellikle toplam yükün belirgin biçimde düştüğü Noel gününe değen pencerelerden gelmektedir.<!-- kaynak: docs/hane_vs_sebeke.md §3 madde 5 (ay ve tatil ayrıştırması) --> Eğitim kümesinde yalnız iki Noel bulunması<!-- kaynak: docs/hane_vs_sebeke.md §3 madde 5 (şebeke train 2012–2013) --> ve tatil bayrağının tatilin büyüklüğünü taşımaması **olası açıklamadır**.

### 6.4 LEAD: gerçek etiketli bina verisi

{{tablo:T06}}'da LEAD modellerinin doğrulama ve test sonuçları, {{tablo:T07}}'de ise test PR-AUC değerleri alt türe göre, rastgele skorun beklenen değeri olan taban değerleriyle birlikte verilmiştir. Final model L1 behavior testte {{sayi:ld_test_l1_behavior_genel_roc_auc}} ROC-AUC ve {{sayi:ld_test_l1_behavior_genel_pr_auc}} genel PR-AUC vermiştir. Davranışsal (`other`) anomalilerde PR-AUC {{sayi:ld_test_l1_behavior_other_pr_auc}} ± {{sayi:ld_test_l1_behavior_other_pr_auc_std}} düzeyinde kalmıştır. Bu değer tabanın ({{sayi:ld_test_l1_behavior_other_taban}}) yaklaşık {{sayi:l1_other_kat}} katıdır, ancak mutlak olarak düşüktür. Donmuş okumalarda ise aynı modelin PR-AUC değeri {{sayi:ld_test_l1_behavior_frozen_pr_auc}}'tür. Genel skorun yüksekliği büyük ölçüde veri kalitesi olaylarından gelmektedir ({{sekil:G19}}).

{{tablo_ekle:T06|LEAD modellerinin doğrulama ve test sonuçları (bina bölmesi, 3 seed ortalaması).}}

{{tablo_ekle:T07|LEAD test PR-AUC değerleri alt türe göre (taban = pozitif oranı).}}

{{sekil_ekle:G19|LEAD test PR-AUC değerleri alt türe göre, taban değerleriyle.}}

Sinir ağı içeren modeller testte final modelden daha yüksek değerler vermiştir: L2-FE full GRU'nun `other` PR-AUC değeri {{sayi:ld_test_l2_fe_full_other_pr_auc}}, genel PR-AUC değeri {{sayi:ld_test_l2_fe_full_genel_pr_auc}}'dir. Ancak aynı öznitelikleri kullanan LightGBM (L1-FE full) bu GRU'dan genel PR-AUC'de daha yüksektir ({{sayi:ld_test_l1_fe_full_genel_pr_auc}}). L5-FE full topluluğu ({{sayi:ld_test_l5_fe_full_genel_roc_auc}} ROC-AUC) ise {{sayi:lead_seed_n}} seed'in {{sayi:lead_l5_seed_w1}} tanesinde fiilen L1-FE'dir. Etiketsiz tahmin artığı L4, genel metriklerde en zayıf modellerden biri olmasına karşın ({{sayi:ld_test_l4_genel_pr_auc}} genel PR-AUC) testte `other` diliminde {{sayi:ld_test_l4_other_pr_auc}} PR-AUC ve en yüksek olay duyarlılığını ({{sayi:ld_test_l4_other_event_recall}}) vermiştir; ancak bu dilimdeki kesinliği düşüktür ({{sayi:ld_test_l4_other_precision}}) ve doğrulamada `other` PR-AUC'si diğer modellerden ayırt edilemiyordu ({{sayi:ld_val_l4_other_pr_auc}}). Bu sonuç, tahmin artığının veri kalitesi olaylarından çok davranış değişimine duyarlı olabileceğini düşündürmekle birlikte test sonrası bir gözlemdir.

{{sekil:G18}}'de görüldüğü gibi doğrulamadan teste PR-AUC değerleri hemen hemen bütün modellerde aynı yönde artmıştır; artış kurallarda (R3) ve etiketsiz modellerde de görülmektedir. Bu, farkın modelden çok parçaların bileşiminden kaynaklandığını düşündürmektedir. {{tablo:@bilesim}}'de görüldüğü gibi test parçalarında kolay yakalanan donmuş okumaların payı daha yüksek, davranışsal anomalilerin payı daha düşüktür. Ayrıca `other` saatlerinin %{{sayi:comp_ilk3_min}}–{{sayi:comp_ilk3_max}}'i her parçanın yalnız üç binasında toplanmaktadır; {{sayi:lead_test_bina}} binalık bir parçada birkaç binanın davranışı sonucu belirlemektedir.

{{sekil_ekle:G18|LEAD'de doğrulamadan teste PR-AUC değişimi (davranışsal ve genel dilim).}}

{{tablo_ekle:@bilesim|LEAD doğrulama ve test parçalarının bileşimi (3 seed ortalaması; betimleyici, seçimde kullanılmamıştır).}}

Bina bazında F1 medyanı final modelde {{sayi:bf_l1_behavior}}, R3 kuralında {{sayi:bf_l0_r3}} ve L1-FE full'de {{sayi:bf_l1_fe_full}} olmuştur. {{sekil:G20}}'de seed 42 için genel ve davranışsal dilimde ROC ve PR eğrileri verilmiştir; davranışsal dilimde bütün modellerin PR eğrisi tabana yakın seyretmektedir.

{{sekil_ekle:G20|LEAD test ROC ve PR eğrileri (seed 42), genel ve davranışsal dilim.}}

{{sekil:G21}}'de alt türlere göre en önemli öznitelikler SHAP değerleriyle {{atif:TA03,TA04}} gösterilmiştir. Davranışsal dilimde {{sayi:lead_seed_n}} seed'in {{sayi:shap_l4semi_ilk}} tanesinde en önemli öznitelik, Seq2Seq tahmin artığından türetilen L4-semi skorudur (G7). Haftalık profil sapması (G4) ise {{sayi:shap_profile_ilk3}} seed'in hepsinde ilk üç öznitelik arasındadır. Boşluk kenarlarında ise önceki saatin değeri ve son boşluktan geçen süre öne çıkmaktadır. Bu çıktı L1-FE modeline aittir; final modelin kayıtlı SHAP çıktısı bulunmadığından yeniden hesaplanmamıştır.

{{sekil_ekle:G21|LEAD'de alt türlere göre en önemli öznitelikler (SHAP; L1-FE, test sonrası gözlem modeli, final model değildir).}}

### 6.5 Sinir ağları, ağaç modelleri ve literatür

{{tablo:@nn_agac}}'da her veri setinde en iyi sinir ağı ile ağaç modeli karşılaştırılmıştır. Hanede sinir ağı topluluğu MAE'de, XGBoost RMSE ve R²'de öndedir. Şebekede XGBoost bütün tahmin metriklerinde öndedir; ancak orada derin modeller hanede seçilen ayarlarla, yeni arama yapılmadan kullanılmıştır. LEAD'de aynı öznitelikleri alan GRU, LightGBM'in gerisinde kalmıştır.

{{tablo_ekle:@nn_agac|Her veri setinde sinir ağı ve ağaç modeli karşılaştırması (test; "en iyi" betimleyicidir, seçim değildir).}}

{{tablo:@literatur}}'de LEAD sonuçları literatürle koşul farklarıyla birlikte verilmiştir. Kaggle birincisinin {{sayi:lit_kaggle_roc}} ROC-AUC değeri, etiketleri gizli farklı binalarda ve geleceğe bakan özniteliklere izin verilen koşullarda elde edilmiştir {{atif:LD2}}. Koşulları buna en çok yaklaşan satırımız L1-OFF'tur ({{sayi:ld_test_l1_off_full_genel_roc_auc}}); bu satır seçime katılmamıştır. Nedensel final modelin değeri ({{sayi:ld_test_l1_behavior_genel_roc_auc}}) bu değerlerle doğrudan karşılaştırılamaz. Hane verisinde literatürdeki çalışmalar çoğunlukla bir adım ileri tahmin, farklı çözünürlük ya da normalize ölçekte hata kullandığından {{atif:LT21}} sayısal kıyas yapılmamış; protokol bakımından en yakın çalışma {{atif:LT14}} yalnız koşul olarak tabloya alınmıştır.

{{tablo_ekle:@literatur|LEAD ve hane sonuçlarının literatürle karşılaştırılması (koşullar farklıdır; doğrudan "daha iyi / daha kötü" sonucu çıkarılmaz).}}

**Test sonrası gözlemler.** Aşağıdaki gözlemler test sonuçları görüldükten sonra yapılmış, hiçbir seçimi değiştirmemiştir ({{tablo:T08}}). (1) LEAD'de doğrulamada final modelle gürültü düzeyinde olan L1-FE full, testte davranışsal dilimde {{sayi:ld_test_l1_fe_full_other_pr_auc}} PR-AUC vermiş ve final modelin ({{sayi:ld_test_l1_behavior_other_pr_auc}}) belirgin biçimde üzerine çıkmıştır. Testteki en yüksek nedensel genel ROC-AUC değeri L5-FE full'e aittir ({{sayi:ld_test_l5_fe_full_genel_roc_auc}}). Protokol gereği final model değiştirilmemiştir. (2) Hanede, test sonuçları görüldükten sonra yalnız doğrulama dönemlerinde iki geliştirme denemesi yapılmıştır: yumuşatılmış ve ham skoru birlikte kullanan A6-dual ve buna düşük tüketim kuralı ekleyen A6-dual+taban. Taban kuralı ders dışından bir öğretim üyesinin önerisidir. Bu varyantlar val-hold'da final yöntemden yüksek olay F1 vermiştir (A6-dual+taban {{sayi:a6_val_hold_a6_dual_floor_f1}}, A3-s2s-norm {{sayi:a6_val_hold_a3_s2s_norm_f1}}). Ancak taban kuralının düşüş duyarlılığı ({{sayi:a6_val_hold_a6_dual_floor_drop}}) büyük ölçüde enjekte düşüşün sabit ve çok düşük tanımından kaynaklanmaktadır. Varyantlar test kümesinde çalıştırılmamıştır ve final sonuç değildir.

{{tablo_ekle:T08|Test sonrası gözlemler (final sonuç değildir; A6 varyantları test kümesinde çalıştırılmamıştır).}}

### 6.6 Hipotezlerin ve hedeflerin durumu

{{tablo:@hedef}}'de araştırma hipotezlerinin ve öneri formundaki hedeflerin durumu kanıt dosyalarıyla birlikte verilmiştir. H1 ve H2 karşılanmış, H4 kısmen karşılanmış, H3 karşılanmamıştır. H4'teki hata analizi ve demo gerçekleşmiş, ancak A3 ile v2 karşılaştırmasının uygulama ve deney betiğinde aynı kuralı kullandığının doğrulanması, v2 ana koda birleştirilmediği için yapılmamıştır. Hp1 ve Hp4 karşılanmış, Hp2 yalnız doğruluk bakımından sınanabilmiştir. Hp3 kısmen karşılanmıştır: seviye kaymalarında LSTM-Autoencoder z-skoru ve Isolation Forest'tan yüksek duyarlılık vermiş, desen anomalilerinde ise iki derin yöntem de z-skorunun gerisinde kalmıştır.

{{tablo_ekle:@hedef|Hipotezlerin ve hedeflerin durumu.}}

## 7. Tartışma

Bu bölümdeki nedensel yorumlar, aksi belirtilmedikçe ayrıca ölçülmemiş **olası açıklamalardır**.

**Hane anomali tespiti neden hedefe ulaşmadı?** Final yöntemin olay F1 değeri doğrulamadan teste belirgin biçimde düşmüş ve {{sayi:hedef_h3_f1}} hedefinin altında kalmıştır. Repodaki analizler bu düşüşün iki kaynağını göstermektedir. Birincisi mevsim farkı ve sabit normalizasyondur. A3'ün standart sapma tablosu eğitim döneminin bütün mevsimlerinden hesaplanmıştır; yazın tahmin hatası küçülmektedir (F10-opt'un bir saat ilerideki MAE'si doğrulamada {{sayi:lv_val_f10_a_h1_mae}}, testte {{sayi:lv_test_f10_a_h1_mae}} kW). Yıllık ölçekle bölünen küçük yaz hataları küçük skor üretir ve kış ağırlıklı val-dev'de seçilen sabit eşik testte daha az alarm verir. İkincisi, aynı tanımla enjekte edilen anomalilerin yazın küçülmesidir. Desen anomalisi geceyi gündüz ortalamasına çektiğinden ve gündüz tüketimi testte daha düşük olduğundan ({{sayi:donem_test_gunduz}} kW, val-dev'de {{sayi:donem_val_dev_gunduz}} kW) desen sapması da küçülmüştür. Bu, desen duyarlılığındaki büyük düşüşle tutarlıdır ({{tablo:@tur}}). Kısacası test, aynı tanımla daha zor bir görev olmuştur. Mevsime duyarlı bir normalizasyon bu etkiyi azaltabilir; protokol gereği test sonrasında denenmemiştir.

Belirsizlik de büyüktür: testte kopya başına ortalama {{sayi:an_test_main_a3_s2s_norm_olay}} olay vardır ve final yöntemin seed'ler arası standart sapması {{sayi:an_test_main_a3_s2s_norm_f1_std}}'dır. Testte en iyi sonucu veren A5-mean-z, z-skoru bileşeni sayesinde mevsim farkından daha az etkilenmiş olabilir. A0 ile A3'ün testte ayırt edilememesi ise tek hanede tahminin kendisinin zor olmasıyla ilişkili olabilir: tahmin hatası büyük olduğunda artığın sinyal/gürültü oranı düşüktür.

**Şebekede sonuçlar neden çok daha yüksek?** Toplulaştırma, tek tek müşterilerin rastgele dalgalanmalarını büyük ölçüde birbirine götürmekte ve geriye düzenli günlük ve haftalık desen kalmaktadır; bu mekanizma ayrıca ölçülmemiştir. Bu, düşük toplulaştırmada hatanın belirgin biçimde arttığını bildiren çalışmayla {{atif:YN23}} uyumludur; bu çalışmada yalnız iki uç düzey ölçülmüş, aradaki geçiş incelenmemiştir. Aynı σ tabanlı anomaliler düzgün bir seride belirgin kalmaktadır. Ancak düşüş anomalisinin mutlak tanımı (yaklaşık sıfır yük) şebekede tam kesinti anlamına geldiğinden her zaman yakalanmakta ve şebeke skorunu bir miktar yükseltmektedir. Şebekede XGBoost'un önde olması, derin modellerin ayarlarının hanede seçilmiş olmasıyla birlikte okunmalıdır; şebekedeki derin model sonuçları bir alt sınırdır.

**LEAD'de genel skor neden yüksek, davranışsal skor neden düşük?** Etiketli anomali saatlerinin büyük kısmı donmuş okuma ve veri boşluğu kenarıdır; bu olaylar basit kurallarla ve eksiklik özniteliklerle kolayca yakalanmaktadır. Genel PR-AUC ve ROC-AUC bu nedenle büyük ölçüde veri kalitesi olaylarını ölçmektedir. Davranışsal anomaliler ise az sayıda binada yoğunlaşmakta ve parçadan parçaya büyük oynaklık göstermektedir. Seed başına {{sayi:lead_val_bina}} doğrulama binası, `other` PR-AUC'deki farkları ayırt etmeye yetmemiş; doğrulamada bütün modeller, "hepsi normal" diyen taban model de dahil, en iyi modelle gürültü düzeyinde kalmıştır. Testte L1-FE full'ün final modelden belirgin biçimde iyi çıkması da bu ayırt etme gücü eksikliğiyle tutarlıdır. SHAP çıktısında davranışsal dilimde Seq2Seq artığının (L4-semi skoru) ve haftalık profil sapmasının öne çıkması, davranışsal anomalilerin "binanın olağan haftalık davranışından sapma" olarak en iyi tarif edildiğini düşündürmektedir.

**Sinir ağları ve ağaç modelleri.** Üç veri setinde de ağaç modelleri sinir ağlarıyla yarışmış ya da onları geçmiştir. Hanede sinir ağı topluluğu yalnız MAE'de öndedir. LEAD'de GRU, aynı özniteliklerle LightGBM'in gerisinde kalmış ve full topluluğunda {{sayi:lead_l5_seed_w1}} seed'de sıfır ağırlık almıştır. Bu bulgu, bina enerji tüketimi anomali verilerinde hazır yöntemleri karşılaştırıp Boosting yöntemlerinin sinir ağlarından iyi sonuç verdiğini bildiren çalışmayla {{atif:LD13}} ve ağaç tabanlı Kaggle birincisiyle {{atif:LD2}} uyumludur. LEAD'de GRU için yalnız {{sayi:lead_nn_trials}} Optuna denemesi yapılabilmiş olması, GRU'nun yetersiz ayarlanmış olabileceğini düşündürmektedir. Buna karşılık sinir ağının en değerli katkısı dolaylı yoldan gelmiştir: Seq2Seq tahmin artığı, LEAD'de davranışsal anomaliler için en önemli öznitelik olmuş ve etiketsiz L4 bu dilimde en yüksek olay duyarlılığını vermiştir.

**Sentetik ve gerçek etiket.** Sentetik enjeksiyon, anomali türüne göre duyarlılığın ölçülmesine ve seed'lerle belirsizliğin tahmin edilmesine olanak vermiştir; ancak gerçek anomalilerin dağılımını yansıtmaz ve büyüklük tanımı sonuçları doğrudan etkiler (şebekede düşüş, hanede yaz deseni). Gerçek etiketli LEAD ise etiketlerin önemli bölümünün veri kalitesi olayı olduğunu ve davranışsal anomalilerin çok daha zor olduğunu göstermiştir. İki değerlendirme birbirini tamamlamaktadır: sentetik etiketler yöntemlerin mekanizmasını, gerçek etiketler pratikteki zorluğu ortaya koymuştur.

**Doğrulama ile test arasındaki farklar.** Üç veri setinde de doğrulama ile test arasında belirgin farklar görülmüş, ancak nedenleri farklı olmuştur: hanede mevsim, şebekede tatil günleri, LEAD'de parça bileşimi. Ortak ders, tek bir doğrulama kümesinin hem model seçiminde hem eşik aktarımında sınırlı kaldığıdır.

## 8. Sınırlılıklar ve Plandan Sapmalar

### 8.1 Sınırlılıklar

- **Tek hane ve sentetik etiket:** Hane sonuçları tek bir haneye aittir; anomali sonuçları gerçek etiket yerine kontrollü enjeksiyona dayanmaktadır.
- **Test mevsimi:** Hane test dönemi kış aylarını içermemektedir; doğrulama ve test mevsimleri farklıdır.
- **Doğrulamanın bağımsızlığı:** Hane modellerinin erken durdurmasında doğrulama kümesinin tamamı kullanılmış, gürültü kuralı val-hold sonuçları görüldükten sonra revize edilmiştir; val-hold bu nedenle tam bağımsız değildir.
- **Nedensellik:** Kısa boşluk interpolasyonu sonraki gözlemi kullanmaktadır; A2'nin skoru pencere içindeki sonraki saatleri de içermektedir.
- **Şebekede arama yok:** Şebeke sonuçları hanede seçilen ayarlarla elde edilmiştir; derin modeller için alt sınırdır.
- **LEAD:** Veri tek yılı ve ticari binaları kapsamaktadır; yalnız {{sayi:lead_seed_n}} bölme seed'i kullanılmıştır; etiketlerin bir kısmı veri kalitesi olayıdır ve bazı tepeler etiketsizdir. L4 eğitim verisinde etiketli anomaliler bulunmaktadır (kontaminasyon). L4-semi'nin doğrulama etiketleriyle erken durdurulması nedeniyle G7 içeren modellerin doğrulama değerleri hafif iyimser olabilir; test bundan etkilenmemiştir.
- **Tekrarlanabilirlik:** XGBoost çıktısı iş parçacığı sayısına bağlıdır; farklı çekirdek sayısına sahip bir makinede sonuçlar birebir tekrarlanmayabilir.

### 8.2 Plandan sapmalar

{{tablo:@sapma}}'da öneri formunda planlanan ile gerçekleşen arasındaki farklar verilmiştir. Öneri formunda anomali tespiti için dört aday yöntem planlanmış, ancak uygulanmamıştır: Transformer tahmini ile K-means kümelemesini birleştiren yöntem {{atif:LT33}}, tahmin artığı eşiğinin uç değer kuramına dayanan POT yöntemiyle belirlenmesi {{atif:LT34}}, nedensel bir LSTM-Autoencoder ile POT eşiği ve tahmin aralığına dayalı tespit {{atif:LT35}}. Bunun nedeni, gerçek etiketli değerlendirmeye (LEAD) öncelik verilmesi ve hane anomali geliştirmesinin 25 Kasım 2026'da dondurulmasıdır.

{{tablo_ekle:@sapma|Öneri formundaki plan ile gerçekleşen arasındaki farklar.}}

Öneri formunda, ders dışından bir öğretim üyesinin önerisiyle geliştirilen bir taban kanalı varyantının (v2) test değerlendirmesi de yer almıştır. Bu değerlendirme test sonrasında yapılmış, ana koda birleştirilmemiş ve final sonuçlara dahil edilmemiştir; bu nedenle sayıları bu raporda kullanılmamıştır. Aynı fikrin yalnız doğrulama dönemlerinde ölçülen biçimi Bölüm 6.5'te test sonrası gözlem olarak verilmiştir.

## 9. Sonuç ve Gelecek Çalışmalar

Bu çalışmada elektrik tüketimi için 24 saatlik tahmin ve anomali tespiti aynı veri hattında, sızıntısız ve tekrarlanabilir bir protokolle ele alınmıştır.

**AS1.** Kapılı tekrarlayan ağlar hane tahmininde naif ve klasik yöntemlerden daha düşük hata vermiştir. Final topluluk F13-ens testte SN168'e göre MAE'yi %{{sayi:fc_f13_test_sn}} azaltmış ve H2 hedefi RMSE'de de karşılanmıştır. Ancak güçlü bir ağaç modeli olan XGBoost, RMSE, R² ve günlük toplamda daha iyi sonuç vermiştir.

**AS2.** GRU ile LSTM testte benzer doğruluk vermiştir ({{sayi:fc_f6_test_mae}} ve {{sayi:fc_f5_test_mae}} kW). Eğitim maliyeti, farklı pencere uzunlukları, öznitelik setleri ve cihazlar nedeniyle güvenilir biçimde karşılaştırılamamıştır.

**AS3.** Hanede tahmin artığına dayanan final yöntem testte basit z-skorundan ayırt edilememiş, {{sayi:hedef_h3_f1}} olay F1 hedefi karşılanmamıştır. Eşikten bağımsız PR-AUC'de A3 ailesi z-skorundan iyi, ancak Isolation Forest ve LSTM-Autoencoder'dan düşüktür. Seviye kaymalarında LSTM-Autoencoder en yüksek duyarlılığı vermiş, desen anomalilerinde ise derin yöntemler z-skorunun gerisinde kalmıştır. Aynı yöntem şebeke düzeyinde z-skorunu açıkça geçmiştir.

**AS4.** Hanede seçilen yöntemler, ayarları değiştirilmeden şebeke yüküne uygulandığında ölçekten bağımsız bütün metriklerde daha yüksek başarı vermiştir: F13-ens'in MAPE* değeri hanede %{{sayi:hs_b_24h_f13_hane_mape}}, şebekede %{{sayi:hs_b_24h_f13_sebeke_mape}}; R² sırasıyla {{sayi:hs_b_24h_f13_hane_r2}} ve {{sayi:hs_b_24h_f13_sebeke_r2}}; final anomali yönteminin olay F1 değeri {{sayi:hsa_a3_s2s_norm_hane_f1}} ve {{sayi:hsa_a3_s2s_norm_sebeke_f1}} olmuştur. Hp4 karşılanmıştır; şebekede en iyi tahmin modeli ise XGBoost olmuştur.

**AS5.** Gerçek etiketli bina verisinde denetimli GRU, LightGBM'in gerisinde kalmış ve final model LightGBM olmuştur. Davranışsal anomaliler bütün modellerde düşük PR-AUC ile yakalanabilmiştir; buna karşılık tahmin artığı, bu anomaliler için en bilgilendirici sinyallerden biri olmuştur.

Çalışmanın üç ana dersi şunlardır: (1) toplulaştırma düzeyi, hem tahminin hem anomali tespitinin başarısını yöntem seçiminden daha fazla belirlemektedir; (2) kış ağırlıklı bir doğrulama döneminde seçilen sabit eşik ve yıllık normalizasyon yaza taşınamamaktadır; (3) tek bir doğrulama kümesi, özellikle {{sayi:lead_val_bina}} binalık parçalarda, modeller arasındaki önemli farkları ayırt edememektedir.

Gelecek çalışmalar için şu adımlar önerilmektedir: mevsime duyarlı normalizasyon ve eşik (ör. ay × saat); tek bölme yerine kayan başlangıçlı (rolling-origin) değerlendirme; LEAD'de model seçiminin eğitim ve doğrulama binalarında bina gruplu çapraz doğrulamayla yapılması; uygulanmayan dört aday yöntemin (Bölüm 8.2) denenmesi; nokta tahmin yerine olasılıksal tahmin; test sonrası geliştirilen A6 varyantlarının görülmemiş bir veride bağımsız olarak sınanması (ör. şebeke verisinin kullanılmayan müşterileri).

## Ekip Katkıları

Proje fikri, kapsamı ve değerlendirme tasarımı ekipçe belirlenmiştir. **Dilara YILDIRIM:** veri hazırlama, kronolojik bölme ve referans modeller; ilk demo uygulaması; literatür taraması ve kaynak doğrulama; final raporun hazırlanması ve sunum. **Şeyda ALTIN:** tahmin ve anomali modellerinin geliştirilmesi; şebeke ve LEAD deneyleri; test değerlendirmeleri; notebook'lar ve demo uygulamasının son hali. Sonuçların yorumlanması ve sözlü savunma ortak sorumluluktur. Taban kanalı (v2) fikri ve ilk uygulaması ders dışından bir öğretim üyesinin önerisidir.

## Kaynaklar

{{kaynakca}}

## Ek A. Ek tablolar

Hane anomali tespitinin zor senaryosundaki sonuçlar {{ek_tablo:T05z}}'de verilmiştir. Testte bütün yöntemlerin olay F1 değerleri ana senaryodakinden düşüktür ve yöntemlerin sıralaması ana senaryodakinden farklıdır.

{{ek_tablo_ekle:T05z|Hane anomali yöntemlerinin zor senaryodaki olay F1 değerleri (val-dev ve val-hold 10, test 5 enjeksiyon seed'i ortalaması) ve test PR-AUC, ROC-AUC değerleri.}}

{{ek_tablo:@lead_secim}}'de LEAD seçim kuralının ikinci adımında kullanılan, referans model L5-FE full'e göre genel PR-AUC farkları verilmiştir (Bölüm 4.9). Bir model, ortalama farkın mutlak değeri sınırı (2·std(Δ)/√n) aşmıyorsa gürültü düzeyinde sayılır ve aday kalır.

{{ek_tablo_ekle:@lead_secim|LEAD doğrulama: L5-FE full'e göre genel PR-AUC farkı (3 bölme seed'i; seçim kuralının ikinci adımı).}}

@bosluk
| Literatürde sık görülen durum | Bu çalışmada yapılan |
|---|---|
| Yalnız bir adım (1 saat) ileri tahmin | 24 saatlik doğrudan çok çıktılı tahmin; ayrıca 1 saat ve günlük toplam düzeyleri |
| Naif referans yöntemin raporlanmaması | Persistence, Seasonal Naive 24 ve 168; her modelin Seasonal Naive 168'e göre kazancı |
| k-katlı çapraz doğrulama, test kümesinin tekrar kullanımı | Kronolojik bölme; hiperparametre araması eğitim içi zamansal katlarda; test bir kez |
| Normalize ölçekte hata | Bütün metrikler ters ölçekleme sonrası kW'ta; MAPE yalnız sıfırdan uzak değerlerde |
| Tek seed, belirsizlik yok | Final modellerde üç seed, ortalama ± standart sapma |
| Kolay sentetik anomali, eşiğin testte seçilmesi | Dört anomali türü, oynaklığa göre ölçekli büyüklük, eşik yalnız doğrulamada; point adjustment yok |
| Gerçek etiketli değerlendirme eksikliği | LEAD1.0 ile gerçek etiketlerde, alt türlere ayrılmış değerlendirme |
@son

@neden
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
@son

@seviye
| Model | h = 1 MAE | h = 1 R² | 24 saat MAE | 24 saat R² | Günlük toplam MAE (kWh) | Günlük toplam R² |
|---|---|---|---|---|---|---|
| F13-ens (final) | {{sayi:lv_test_f13_a_h1_mae}} | {{sayi:lv_test_f13_a_h1_r2}} | {{sayi:lv_test_f13_b_24h_mae}} | {{sayi:lv_test_f13_b_24h_r2}} | {{sayi:lv_test_f13_c_daily_mae}} | {{sayi:lv_test_f13_c_daily_r2}} |
| F10-opt Seq2Seq | {{sayi:lv_test_f10_a_h1_mae}} | {{sayi:lv_test_f10_a_h1_r2}} | {{sayi:lv_test_f10_b_24h_mae}} | {{sayi:lv_test_f10_b_24h_r2}} | {{sayi:lv_test_f10_c_daily_mae}} | {{sayi:lv_test_f10_c_daily_r2}} |
| F5-opt LSTM | {{sayi:lv_test_f5_a_h1_mae}} | {{sayi:lv_test_f5_a_h1_r2}} | {{sayi:lv_test_f5_b_24h_mae}} | {{sayi:lv_test_f5_b_24h_r2}} | {{sayi:lv_test_f5_c_daily_mae}} | {{sayi:lv_test_f5_c_daily_r2}} |
| F12-L336 XGBoost | {{sayi:lv_test_f12_a_h1_mae}} | {{sayi:lv_test_f12_a_h1_r2}} | {{sayi:lv_test_f12_b_24h_mae}} | {{sayi:lv_test_f12_b_24h_r2}} | {{sayi:lv_test_f12_c_daily_mae}} | {{sayi:lv_test_f12_c_daily_r2}} |
| F1 Seasonal Naive 24 | {{sayi:lv_test_f1_a_h1_mae}} | {{sayi:lv_test_f1_a_h1_r2}} | {{sayi:lv_test_f1_b_24h_mae}} | {{sayi:lv_test_f1_b_24h_r2}} | {{sayi:lv_test_f1_c_daily_mae}} | {{sayi:lv_test_f1_c_daily_r2}} |
| F2 Seasonal Naive 168 | {{sayi:lv_test_f2_a_h1_mae}} | {{sayi:lv_test_f2_a_h1_r2}} | {{sayi:lv_test_f2_b_24h_mae}} | {{sayi:lv_test_f2_b_24h_r2}} | {{sayi:lv_test_f2_c_daily_mae}} | {{sayi:lv_test_f2_c_daily_r2}} |
@son

@tur
| Yöntem | val-dev | val-hold | test |
|---|---|---|---|
| A0 z-skoru | {{sayi:at_val_dev_a0_spike}} / {{sayi:at_val_dev_a0_drop}} / {{sayi:at_val_dev_a0_level_shift}} / {{sayi:at_val_dev_a0_pattern}} | {{sayi:at_val_hold_a0_spike}} / {{sayi:at_val_hold_a0_drop}} / {{sayi:at_val_hold_a0_level_shift}} / {{sayi:at_val_hold_a0_pattern}} | {{sayi:at_test_a0_spike}} / {{sayi:at_test_a0_drop}} / {{sayi:at_test_a0_level_shift}} / {{sayi:at_test_a0_pattern}} |
| A1 Isolation Forest | {{sayi:at_val_dev_a1_spike}} / {{sayi:at_val_dev_a1_drop}} / {{sayi:at_val_dev_a1_level_shift}} / {{sayi:at_val_dev_a1_pattern}} | {{sayi:at_val_hold_a1_spike}} / {{sayi:at_val_hold_a1_drop}} / {{sayi:at_val_hold_a1_level_shift}} / {{sayi:at_val_hold_a1_pattern}} | {{sayi:at_test_a1_spike}} / {{sayi:at_test_a1_drop}} / {{sayi:at_test_a1_level_shift}} / {{sayi:at_test_a1_pattern}} |
| A2 LSTM-Autoencoder | {{sayi:at_val_dev_a2_spike}} / {{sayi:at_val_dev_a2_drop}} / {{sayi:at_val_dev_a2_level_shift}} / {{sayi:at_val_dev_a2_pattern}} | {{sayi:at_val_hold_a2_spike}} / {{sayi:at_val_hold_a2_drop}} / {{sayi:at_val_hold_a2_level_shift}} / {{sayi:at_val_hold_a2_pattern}} | {{sayi:at_test_a2_spike}} / {{sayi:at_test_a2_drop}} / {{sayi:at_test_a2_level_shift}} / {{sayi:at_test_a2_pattern}} |
| A3-s2s-norm (final) | {{sayi:at_val_dev_a3_s2s_norm_spike}} / {{sayi:at_val_dev_a3_s2s_norm_drop}} / {{sayi:at_val_dev_a3_s2s_norm_level_shift}} / {{sayi:at_val_dev_a3_s2s_norm_pattern}} | {{sayi:at_val_hold_a3_s2s_norm_spike}} / {{sayi:at_val_hold_a3_s2s_norm_drop}} / {{sayi:at_val_hold_a3_s2s_norm_level_shift}} / {{sayi:at_val_hold_a3_s2s_norm_pattern}} | {{sayi:at_test_a3_s2s_norm_spike}} / {{sayi:at_test_a3_s2s_norm_drop}} / {{sayi:at_test_a3_s2s_norm_level_shift}} / {{sayi:at_test_a3_s2s_norm_pattern}} |
| A5-mean-z | {{sayi:at_val_dev_a5_mean_z_spike}} / {{sayi:at_val_dev_a5_mean_z_drop}} / {{sayi:at_val_dev_a5_mean_z_level_shift}} / {{sayi:at_val_dev_a5_mean_z_pattern}} | {{sayi:at_val_hold_a5_mean_z_spike}} / {{sayi:at_val_hold_a5_mean_z_drop}} / {{sayi:at_val_hold_a5_mean_z_level_shift}} / {{sayi:at_val_hold_a5_mean_z_pattern}} | {{sayi:at_test_a5_mean_z_spike}} / {{sayi:at_test_a5_mean_z_drop}} / {{sayi:at_test_a5_mean_z_level_shift}} / {{sayi:at_test_a5_mean_z_pattern}} |
@son

@hane_sebeke
| Görev | Model / yöntem | Ölçü | Hane | Şebeke |
|---|---|---|---|---|
| Tahmin | F13-ens (final) | MAPE* (%) | {{sayi:hs_b_24h_f13_hane_mape}} | {{sayi:hs_b_24h_f13_sebeke_mape}} |
| Tahmin | F13-ens (final) | R² | {{sayi:hs_b_24h_f13_hane_r2}} | {{sayi:hs_b_24h_f13_sebeke_r2}} |
| Tahmin | F13-ens (final) | SN168'e göre kazanç (%) | {{sayi:hs_b_24h_f13_hane_sn}} | {{sayi:hs_b_24h_f13_sebeke_sn}} |
| Tahmin | F12-L336 XGBoost | SN168'e göre kazanç (%) | {{sayi:hs_b_24h_f12_hane_sn}} | {{sayi:hs_b_24h_f12_sebeke_sn}} |
| Tahmin | F3-cal Ridge | SN168'e göre kazanç (%) | {{sayi:hs_b_24h_f3_hane_sn}} | {{sayi:hs_b_24h_f3_sebeke_sn}} |
| Tahmin | F2 Seasonal Naive 168 | MAPE* (%) | {{sayi:hs_b_24h_f2_hane_mape}} | {{sayi:hs_b_24h_f2_sebeke_mape}} |
| Anomali | A0 z-skoru | olay F1 | {{sayi:hsa_a0_hane_f1}} | {{sayi:hsa_a0_sebeke_f1}} |
| Anomali | A3-s2s-norm (final) | olay F1 | {{sayi:hsa_a3_s2s_norm_hane_f1}} | {{sayi:hsa_a3_s2s_norm_sebeke_f1}} |
| Anomali | A5-mean-z | olay F1 | {{sayi:hsa_a5_mean_z_hane_f1}} | {{sayi:hsa_a5_mean_z_sebeke_f1}} |
| Anomali | A3-s2s-norm (final) | PR-AUC | {{sayi:hsa_a3_s2s_norm_hane_prauc}} | {{sayi:hsa_a3_s2s_norm_sebeke_prauc}} |
| Anomali | A3-s2s-norm (final) | olay duyarlılığı / kesinliği | {{sayi:hsa_a3_s2s_norm_hane_r}} / {{sayi:hsa_a3_s2s_norm_hane_p}} | {{sayi:hsa_a3_s2s_norm_sebeke_r}} / {{sayi:hsa_a3_s2s_norm_sebeke_p}} |
@son

@bilesim
| Parça | Donmuş okuma payı | Davranışsal (`other`) pay | Paylaşılan olay payı | `other` PR-AUC tabanı |
|---|---|---|---|---|
| Eğitim | {{sayi:comp_train_frozen_pay}} | {{sayi:comp_train_other_pay}} | {{sayi:comp_train_paylasilan_olay_pay}} | {{sayi:comp_train_other_taban}} |
| Doğrulama | {{sayi:comp_val_frozen_pay}} | {{sayi:comp_val_other_pay}} | {{sayi:comp_val_paylasilan_olay_pay}} | {{sayi:comp_val_other_taban}} |
| Test | {{sayi:comp_test_frozen_pay}} | {{sayi:comp_test_other_pay}} | {{sayi:comp_test_paylasilan_olay_pay}} | {{sayi:comp_test_other_taban}} |
@son

@nn_agac
| Veri | Ölçü (test) | Sinir ağı | Ağaç modeli | Koşul notu |
|---|---|---|---|---|
| Hane | 24 saat MAE (kW) | F13-ens: {{sayi:fc_f13_test_mae}} | XGBoost: {{sayi:fc_f12_test_mae}} | İkisi de hane doğrulamasında ayarlandı |
| Hane | 24 saat RMSE (kW) | F13-ens: {{sayi:fc_f13_test_rmse}} | XGBoost: {{sayi:fc_f12_test_rmse}} | F10-opt L1 kaybıyla eğitildi |
| Hane | Günlük toplam MAE (kWh) | F13-ens: {{sayi:lv_test_f13_c_daily_mae}} | XGBoost: {{sayi:lv_test_f12_c_daily_mae}} | Topluluk ağırlıkları saatlik MAE için seçildi |
| Şebeke | 24 saat MAPE* (%) | F13-ens: {{sayi:hs_b_24h_f13_sebeke_mape}} | XGBoost: {{sayi:hs_b_24h_f12_sebeke_mape}} | Derin modellerin ayarları hanede seçildi, şebekede arama yok |
| LEAD | Genel PR-AUC | L2-FE full (GRU): {{sayi:ld_test_l2_fe_full_genel_pr_auc}} | L1-FE full (LightGBM): {{sayi:ld_test_l1_fe_full_genel_pr_auc}} | Aynı öznitelikler; GRU için daha az Optuna denemesi |
| LEAD | `other` PR-AUC | L2-FE full (GRU): {{sayi:ld_test_l2_fe_full_other_pr_auc}} | L1-FE full (LightGBM): {{sayi:ld_test_l1_fe_full_other_pr_auc}} | Taban {{sayi:ld_test_l1_fe_full_other_taban}} |
@son

@literatur
| Çalışma | Veri ve görev | Bildirilen değer | Bu çalışmanın karşılığı | Koşul farkları |
|---|---|---|---|---|
| Fu vd. (Kaggle LEAD birincisi) {{atif:LD2}} | LEAD, saat düzeyi denetimli sınıflandırma | ROC-AUC {{sayi:lit_kaggle_roc}} | L1-OFF: {{sayi:ld_test_l1_off_full_genel_roc_auc}}; final (nedensel): {{sayi:ld_test_l1_behavior_genel_roc_auc}} | Etiketleri gizli farklı binalar; geleceğe bakan öznitelik serbest; yalnız ROC-AUC. Bu çalışmada {{sayi:lead_bina}} etiketli bina kendi içinde bölündü ve ana sonuç nedenseldir |
| Buaprakhong vd. {{atif:YN19}} | LEAD, öznitelik mühendisliği ve makine öğrenmesi | ROC-AUC {{sayi:lit_tech_roc}} | Final: {{sayi:ld_test_l1_behavior_genel_roc_auc}} | Bölme ve nedensellik koşulları bu raporda ayrıntılı olarak karşılaştırılmamıştır |
| Gulati ve Arjunan (PyOD yöntemleri) {{atif:LD1}} | LEAD, denetimsiz yöntemler | Nokta F1 {{sayi:lit_pyod_lo}}–{{sayi:lit_pyod_hi}} | Isolation Forest: F1 {{sayi:ld_test_if_behavior_genel_f1}} | Gün düzeyinde etiket ve rastgele bölme; burada saat düzeyi ve bina bölmesi |
| Gasparin vd. {{atif:LT14}} | IHEPC, gün öncesi tahmin, kronolojik test | – | F13-ens MAE {{sayi:fc_f13_test_mae}} kW | Ön işleme, öznitelik ve test dönemi farklı; sayısal kıyas yapılmamıştır |
@son

@hedef
| Kod | Hipotez / hedef | Gerçekleşen (test) | Durum | Kanıt |
|---|---|---|---|---|
| H1 | Sızıntısız, testlerle doğrulanmış veri hattı | Kronolojik ve bina bölmesi, yalnız eğitimde uydurma, nedensellik testleri (Bölüm 4.2) | Karşılandı | `tests/`, `docs/final_test_protokolu.md` |
| H2 | En iyi modelin test RMSE'si SN168'den en az %{{sayi:hedef_h2_rmse}} düşük | F13-ens RMSE'si SN168'den %{{sayi:h2_rmse_kazanc}} düşük | Karşılandı | `results/tables/final_forecast_val_vs_test.csv` |
| H3 | Olay F1 ≥ {{sayi:hedef_h3_f1}}; derin yöntemin PR-AUC'si referanslardan yüksek | Olay F1 {{sayi:an_test_main_a3_s2s_norm_f1}}. PR-AUC: A3 {{sayi:an_test_main_a3_s2s_norm_prauc}}, A0 {{sayi:an_test_main_a0_prauc}}, A1 {{sayi:an_test_main_a1_prauc}}, A2 {{sayi:an_test_main_a2_prauc}} (çevrimdışı) | **Karşılanmadı** (PR-AUC kısmı kısmen) | `results/tables/final_anomaly_val_vs_test.csv` |
| H4 | Hata analizi ve çalışan demo; A3 ile v2 karşılaştırmasının uygulama ve deney betiğinde aynı kuralı kullandığının doğrulanması | Enjeksiyonsuz testte en yüksek skorlu olaylar, alt tür ve parça bileşimi analizi; Streamlit demo. A3–v2 kural tutarlılığı doğrulanmadı | Kısmen (v2 ana koda birleştirilmedi) | `results/tables/anomaly_test_top_events_clean.csv`, `app/` |
| Hp1 | LSTM ve GRU test RMSE'si SN168 ve Ridge'den düşük | RMSE (kW): LSTM {{sayi:fc_f5_test_rmse}}, GRU {{sayi:fc_f6_test_rmse}}, SN168 {{sayi:fc_f2_test_rmse}}, Ridge {{sayi:fc_f3_test_rmse}}. Ek bilgi, MAE: LSTM {{sayi:fc_f5_test_mae}}, GRU {{sayi:fc_f6_test_mae}}, SN168 {{sayi:fc_f2_test_mae}}, Ridge {{sayi:fc_f3_test_mae}} | Karşılandı | `results/tables/final_forecast_val_vs_test.csv` |
| Hp2 | GRU benzer doğruluğu daha az parametre ve sürede verir | MAE benzer; parametre GRU {{sayi:param_f6_c}}, LSTM {{sayi:param_f5_opt}} (farklı yapılandırma); süre karşılaştırılamaz | Kısmen sınandı | `results/experiments.csv`, model kayıtları |
| Hp3 | Derin yöntemler seviye kayması ve desende z-skoru ve IF'den iyi | Seviye kayması duyarlılığı: A3 {{sayi:at_test_a3_s2s_norm_level_shift}}, A2 {{sayi:at_test_a2_level_shift}}, A0 {{sayi:at_test_a0_level_shift}}, A1 {{sayi:at_test_a1_level_shift}}. Desen: A3 {{sayi:at_test_a3_s2s_norm_pattern}}, A2 {{sayi:at_test_a2_pattern}}, A0 {{sayi:at_test_a0_pattern}}, A1 {{sayi:at_test_a1_pattern}} | Kısmen: seviye kaymasında yalnız A2 önde; desende karşılanmadı | `results/tables/anomaly_protocol_test.csv` |
| Hp4 | Şebekede ölçekten bağımsız metriklerde (MAPE, R², olay F1) hane düzeyinden daha yüksek başarı | Hane → şebeke: F13-ens MAPE* %{{sayi:hs_b_24h_f13_hane_mape}} → %{{sayi:hs_b_24h_f13_sebeke_mape}}, R² {{sayi:hs_b_24h_f13_hane_r2}} → {{sayi:hs_b_24h_f13_sebeke_r2}}; A3-s2s-norm olay F1 {{sayi:hsa_a3_s2s_norm_hane_f1}} → {{sayi:hsa_a3_s2s_norm_sebeke_f1}} | Karşılandı | `results/eld/tables/hane_vs_sebeke_forecast.csv`, `hane_vs_sebeke_anomaly.csv` |
| AS5 | LEAD'de GRU, kurallardan ve ağaç modelinden iyi | Doğrulamada GRU modelleri genel PR-AUC'de en iyi modele (L5-FE full) göre gürültü sınırını aşan farkla geride; testte L2-FE full {{sayi:ld_test_l2_fe_full_genel_pr_auc}}, L1-FE full {{sayi:ld_test_l1_fe_full_genel_pr_auc}} | Desteklenmedi | `results/lead/tables/val_selection_v2.csv`, `test_summary_val_vs_test.csv` |
@son

@lead_secim
| Model | Ortalama genel PR-AUC | Ortalama fark | Sınır | Seed başına fark (en küçük … en büyük) | İkinci adımın sonucu |
|---|---|---|---|---|---|
| L5-FE full (referans) | {{sayi:sel_l5_fe_full_genel}} | – | – | – | Aday (referans; sinir ağı sayılmadı) |
| L1-FE full | {{sayi:sel_l1_fe_full_genel}} | {{sayi:sel_l1_fe_full_fark}} | {{sayi:sel_l1_fe_full_2se}} | {{sayi:seedfark_l1_fe_full_min}} … {{sayi:seedfark_l1_fe_full_max}} | Aday |
| L1-I full | {{sayi:sel_l1_i_full_genel}} | {{sayi:sel_l1_i_full_fark}} | {{sayi:sel_l1_i_full_2se}} | {{sayi:seedfark_l1_i_full_min}} … {{sayi:seedfark_l1_i_full_max}} | Aday |
| L1 behavior (final) | {{sayi:sel_l1_behavior_genel}} | {{sayi:sel_l1_behavior_fark}} | {{sayi:sel_l1_behavior_2se}} | {{sayi:seedfark_l1_behavior_min}} … {{sayi:seedfark_l1_behavior_max}} | Aday; basitlik sırasıyla seçildi |
| L2-FE full | {{sayi:sel_l2_fe_full_genel}} | {{sayi:sel_l2_fe_full_fark}} | {{sayi:sel_l2_fe_full_2se}} | {{sayi:seedfark_l2_fe_full_min}} … {{sayi:seedfark_l2_fe_full_max}} | Elendi |
| L2-FE behavior | {{sayi:sel_l2_fe_behavior_genel}} | {{sayi:sel_l2_fe_behavior_fark}} | {{sayi:sel_l2_fe_behavior_2se}} | {{sayi:seedfark_l2_fe_behavior_min}} … {{sayi:seedfark_l2_fe_behavior_max}} | Elendi |
| L2 full | {{sayi:sel_l2_full_genel}} | {{sayi:sel_l2_full_fark}} | {{sayi:sel_l2_full_2se}} | {{sayi:seedfark_l2_full_min}} … {{sayi:seedfark_l2_full_max}} | Elendi |
| L2 behavior | {{sayi:sel_l2_behavior_genel}} | {{sayi:sel_l2_behavior_fark}} | {{sayi:sel_l2_behavior_2se}} | {{sayi:seedfark_l2_behavior_min}} … {{sayi:seedfark_l2_behavior_max}} | Elendi |
@son

@sapma
| Konu | Planlanan | Gerçekleşen | Gerekçe |
|---|---|---|---|
| Anomali aday yöntemleri | Transformer–K-means, POT eşiği, nedensel LSTM-Autoencoder + POT, tahmin aralığı | Uygulanmadı | Gerçek etiketli değerlendirmeye (LEAD) öncelik verildi; hane anomali geliştirmesi donduruldu |
| Veri setleri | Hane ana veri | Şebeke (ELD) ve LEAD1.0 eklendi | Toplulaştırma etkisini ve gerçek etiketlerle başarıyı ölçmek |
| Pencere uzunluğu | {{sayi:plan_lookback}} saat | {{sayi:lookback_f10_opt}} saat | Doğrulamadaki pencere ızgarası |
| Anomali artığı | GRU tahmin artığı | Seq2Seq (F10-opt) artığı | Doğrulamada en iyi tahmin modeli; GRU anomalide kullanılmadı |
| Hane anomali seçim kuralı | Gürültü ölçütü \|ort\| ≤ std | \|ort\| ≤ {{sayi:noise_k}}·std/√n (revizyon 1) | İlk ölçüt seed sayısı arttıkça gevşiyordu; val-hold sonrası değişti |
| Hava durumu öznitelikleri | Ek öznitelik seti | Ana modellerde kullanılmadı | Doğrulamada katkı vermedi |
| LEAD L3 (CNN + GRU) | Eğitilecekti | Eğitilmedi; yerine öznitelik mühendisliği (L-FE) | L2 GRU'nun LightGBM'in gerisinde kaldığı görüldükten sonra davranışı betimleyen öznitelikler önceliklendirildi |
| LEAD'de LSTM-Autoencoder | Değerlendirilecekti | Kullanılmadı | Hanede olay düzeyinde yöntemlerin en zayıfıydı |
| LEAD seçim kuralı | Genel PR-AUC | `other` PR-AUC → genel PR-AUC → sinir ağı → basitlik | Proje konusu davranışsal anomali; doğrulama sonrası, test öncesi değiştirildi |
| v2 taban kanalı | Formda test sonuçlarıyla yer aldı | Ana koda birleştirilmedi; final sonuç değil | Ders dışından bir öğretim üyesinin önerisi; test sonrası yapıldı |
@son
