# Literatür özetleri

`scripts/verify_dois.py` doğrulamasından sonra yazıldı (2026-11-28). Her özet **yalnızca okunabilen abstract'tan** yazılmıştır; abstract'ı okunamayan kaynaklar **yalnız künye** olarak işaretlidir ve onlarda içerik iddiası yoktur (yalnızca projedeki yeri, repo belgelerinden). Özet metni bazı kaynaklarda kesik geldiği için bazı özetlerde sonuç yazılmamıştır. Literatür sayıları bizim sonuçlarımızla **doğrudan kıyaslanamaz** (veri, çözünürlük, ufuk, bölme, metrik farkları; `docs/literatur_taramasi.md` §4).

**Kaynak yılı kuralı** (rapor_plani.md): 3. bölüm ağırlıklı olarak 2022–2026 kaynaklarına dayanır; 2022 öncesi kaynak yalnız kullanılan yöntemin/aracın orijinal makalesi ya da veri seti künyesi olarak kullanılır. Kural gereği kaynakçadan çıkarılanlar aşağıda **⊘ çıkarıldı – yıl kuralı** diye işaretlidir (özetleri bilgi için durur; rapora girmez).

Kısaltmalar: **dogrulandi** = başlık, ilk yazar ve yıl DOI kaydıyla uyuştu; **duzeltildi** = künye düzeltildi; **url_dogrulandi** = DOI'siz, resmi sayfaya erişildi.

## Veri setleri

**LT1** · G. Hebrail and A. Berard, "Individual Household Electric Power Consumption," UCI Machine Learning Repository, 2006, doi: 10.24432/C58K54.

- doi: [10.24432/C58K54](https://doi.org/10.24432/C58K54) · durum: duzeltildi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Ana veri setimiz (UCI IHEPC). DataCite kaydında yayın yılı 2006; UCI sayfasında bağış tarihi 2012 olarak görünür (repo notu).

**LT2** · A. Trindade, "ElectricityLoadDiagrams20112014," UCI Machine Learning Repository, 2015, doi: 10.24432/C58C86.

- doi: [10.24432/C58C86](https://doi.org/10.24432/C58C86) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Şebeke düzeyi ek deneyimizin veri seti (UCI ElectricityLoadDiagrams20112014).

**LD3** · M. Gulati and P. Arjunan, "Large-scale Energy Anomaly Detection (LEAD)," Kaggle Community Prediction Competition, 2022. [Online]. Available: https://www.kaggle.com/competitions/energy-anomaly-detection (Erişim: 2026-11-28)

- URL: https://www.kaggle.com/competitions/energy-anomaly-detection (erişim 2026-11-28) · durum: url_dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: LEAD Kaggle yarışma sayfası; LEAD verisinin (train.csv) resmi kaynağı.

**LD4** · samy101, "lead-dataset," GitHub repository. [Online]. Available: https://github.com/samy101/lead-dataset (Erişim: 2026-11-28)

- URL: https://github.com/samy101/lead-dataset (erişim 2026-11-28) · durum: url_dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: LEAD1.0 veri setinin GitHub deposu.

## IHEPC üzerinde tahmin

~~**LT3**~~ **⊘ çıkarıldı – yıl kuralı** · Marino, "Building energy load forecasting using Deep Neural Networks," 2016

- doi: [10.1109/IECON.2016.7793413](https://doi.org/10.1109/IECON.2016.7793413) · durum: dogrulandi · özet kaynağı: abstract
- Tek bir konut müşterisinin elektrik tüketiminde (IHEPC) standart LSTM ile LSTM tabanlı Seq2Seq mimarisini 1 dakika ve 1 saat çözünürlükte karşılaştırır. Standart LSTM 1 dakikalık veride başarısız olurken saatlik veride iyi çalışmış, Seq2Seq ise iki çözünürlükte de iyi sonuç vermiştir. Final modelimizin Seq2Seq-LSTM (F10) olmasının öncül kaynağıdır.

~~**LT4**~~ **⊘ çıkarıldı – yıl kuralı** · Mocanu, "Deep learning for estimating building energy consumption," 2016

- doi: [10.1016/j.segan.2016.02.005](https://doi.org/10.1016/j.segan.2016.02.005) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Bina enerji tüketimi için derin öğrenme; literatür taramasında IHEPC kullanımı 'doğrulanmalı' olarak işaretli.

**LT5** · T.-Y. Kim and S.-B. Cho, "Predicting residential energy consumption using CNN-LSTM neural networks," *Energy*, vol. 182, pp. 72–81, 2019, doi: 10.1016/j.energy.2019.05.230.

- doi: [10.1016/j.energy.2019.05.230](https://doi.org/10.1016/j.energy.2019.05.230) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: IHEPC üzerinde CNN-LSTM; F11 CNN-LSTM mimarimizin kaynağı (literatur.md).

~~**LT6**~~ **⊘ çıkarıldı – yıl kuralı** · Kim, "Electric Energy Consumption Prediction by Deep Learning with State Explainable Autoencoder," 2019

- doi: [10.3390/en12040739](https://doi.org/10.3390/en12040739) · durum: dogrulandi · özet kaynağı: abstract
- Durumu açıklanabilir bir otokodlayıcı (projector + predictor) ile son 60 dakikadan 15–60 dakika ilerisini tahmin eder; beş yıllık hane verisinde (IHEPC) MSE 0,384 bildirir ve durumları t-SNE ile görselleştirir. Çok kısa ufuk nedeniyle bizim 24 saatlik görevimizle doğrudan kıyaslanamaz; ufuk farkını anlatırken örnek olarak kullanılır.

~~**LT7**~~ **⊘ çıkarıldı – yıl kuralı** · Le, "Improving Electric Energy Consumption Prediction Using CNN and Bi-LSTM," 2019

- doi: [10.3390/app9204237](https://doi.org/10.3390/app9204237) · durum: dogrulandi · özet kaynağı: abstract
- IHEPC verisinde iki CNN ile öznitelik çıkarıp iki katmanlı Bi-LSTM ile tahmin yapan EECP-CBL modelini önerir ve literatürdeki modellerden daha iyi olduğunu bildirir. Özette protokol (bölme, ölçek, ufuk) verilmez. Hibrit CNN+RNN çizgisinin örneği olarak anılır.

~~**LT8**~~ **⊘ çıkarıldı – yıl kuralı** · Ullah, "Short-Term Prediction of Residential Power Energy Consumption via CNN and Multi-Layer Bi-Directional LSTM Networks," 2020

- doi: [10.1109/ACCESS.2019.2963045](https://doi.org/10.1109/ACCESS.2019.2963045) · durum: dogrulandi · özet kaynağı: abstract
- CNN ile çok katmanlı çift yönlü LSTM'yi (M-BDLSTM) birleştiren hibrit bir kısa vadeli konut tüketimi tahmin modeli önerir; ilk adımda veri temizlenir ve aykırı değerler giderilir. Özetin okunabilen kısmında sayısal sonuç yoktur. Literatür taramamızda bölme yöntemi (k-katlı CV) eleştirisinin örneğidir.

~~**LT9**~~ **⊘ çıkarıldı – yıl kuralı** · Khan, "Towards Efficient Electricity Forecasting in Residential and Commercial Buildings: A Novel Hybrid CNN with a LSTM-AE based Framework," 2020

- doi: [10.3390/s20051399](https://doi.org/10.3390/s20051399) · durum: dogrulandi · özet kaynağı: abstract
- Konut ve ticari binalarda akıllı sayaç verisiyle enerji tahmini için CNN + LSTM-Otokodlayıcı hibrit modeli önerir; CNN öznitelik çıkarır, LSTM kodlayıcı dizi temsili üretir. Okunabilen özette sayısal sonuç yoktur. Otokodlayıcı bileşenli tahmin mimarilerine örnek; aykırı değerleri silen ön işlemesi anomali göreviyle çelişki örneği olarak anılır.

~~**LT10**~~ **⊘ çıkarıldı – yıl kuralı** · Sajjad, "A Novel CNN-GRU-Based Hybrid Approach for Short-Term Residential Load Forecasting," 2020

- doi: [10.1109/ACCESS.2020.3009537](https://doi.org/10.1109/ACCESS.2020.3009537) · durum: dogrulandi · özet kaynağı: abstract
- CNN ile öznitelik çıkarıp GRU ile dizi öğrenen hibrit bir kısa vadeli konut yükü tahmin çerçevesi önerir (veri arıtma + eğitim aşamaları). Okunabilen özette sayısal sonuç yoktur. GRU'nun (F6) konut tahmininde kullanımı için örnek kaynaktır.

~~**LT11**~~ **⊘ çıkarıldı – yıl kuralı** · Khan, "Electrical Energy Prediction in Residential Buildings for Short-Term Horizons Using Hybrid Deep Learning Strategy," 2020

- doi: [10.3390/app10238634](https://doi.org/10.3390/app10238634) · durum: dogrulandi · özet kaynağı: abstract
- CNN ve çok katmanlı çift yönlü GRU'dan (MB-GRU) oluşan iki aşamalı bir konut yükü tahmin yöntemi önerir; RMSE, MSE ve MAE ile değerlendirir ve IHEPC dahil kıyas verilerinde hatanın belirgin düştüğünü bildirir. Ufuk ve bölme özette yoktur. Hibrit RNN çizgisinin örneğidir.

~~**LT12**~~ **⊘ çıkarıldı – yıl kuralı** · Bu, "Time Series Forecasting with Multi-Headed Attention-Based Deep Learning for Residential Energy Consumption," 2020

- doi: [10.3390/en13184722](https://doi.org/10.3390/en13184722) · durum: dogrulandi · özet kaynağı: abstract
- Çok başlı dikkat ile evrişimli tekrarlayan ağı birleştiren bir model önerir; UCI hane verisinde (2.075.259 kayıt) önceki en iyi derin modele göre hatayı %31,01 azalttığını bildirir. Kazanç göreli verildiği için mutlak ölçek bilinmez. Dikkat tabanlı alternatifler için kaynak.

~~**LT13**~~ **⊘ çıkarıldı – yıl kuralı** · Yan, "Multi-Step Short-Term Power Consumption Forecasting with a Hybrid Deep Learning Strategy," 2018

- doi: [10.3390/en11113089](https://doi.org/10.3390/en11113089) · durum: dogrulandi · özet kaynağı: abstract
- Tek hane tüketimi için CNN-LSTM hibrit modeli önerir ve tek adımlı tahmini çok adımlı stratejiye genişletir; yazarlar literatürün çoğunun yalnız bir adım ileri tahmin yaptığını eleştirir. Okunabilen özette sayısal sonuç yoktur. 24 saatlik çok adımlı tahmin ve naif referans gerekçemiz için kaynak.

**LT14** · A. Gasparin, S. Lukovic, and C. Alippi, "Deep learning for time series forecasting: The electric load case," *CAAI Transactions on Intelligence Technology*, vol. 7, no. 1, pp. 1–25, 2022, doi: 10.1049/cit2.12060.

- doi: [10.1049/cit2.12060](https://doi.org/10.1049/cit2.12060) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Elektrik yükü tahmininde ileri beslemeli, tekrarlayan, Seq2Seq ve zamansal evrişimli ağları dört gerçek veri setinde gün öncesi tahmin için karşılaştırır. Bize protokolü en yakın çalışmadır (aynı hane verisi, gün öncesi, kronolojik test); literatür kıyasımızın ana dayanağıdır (literatur_taramasi.md §5.1).

~~**LT15**~~ **⊘ çıkarıldı – yıl kuralı** · Ozcan, "Energy Load Forecasting Using a Dual-Stage Attention-Based Recurrent Neural Network," 2021

- doi: [10.3390/s21217115](https://doi.org/10.3390/s21217115) · durum: dogrulandi · özet kaynağı: abstract
- Kodlayıcı ve çözücüde dikkat kullanan çift aşamalı dikkatli tekrarlayan ağ ile kısa vadeli yük tahmini önerir; okunabilen özette sayısal sonuç yoktur. Kodlayıcı–çözücü (Seq2Seq) mimarilerine dikkat eklenmesinin örneğidir; literatür taramamızda birimsiz sonuç bildirimi örneği olarak anılır.

~~**LT16**~~ **⊘ çıkarıldı – yıl kuralı** · Khan, "Atrous Convolutions and Residual GRU Based Architecture for Matching Power Demand with Supply," 2021

- doi: [10.3390/s21217191](https://doi.org/10.3390/s21217191) · durum: dogrulandi · özet kaynağı: abstract
- Atrous evrişim katmanları ile artık bağlantılı GRU'yu birleştiren bir kısa vadeli enerji tahmin çerçevesi önerir; veri akıllı sayaç ve güneş santrallerinden toplanır ve normalize edilir. Okunabilen özette sayısal sonuç kesik. GRU tabanlı hibritlerin örneği.

~~**LT17**~~ **⊘ çıkarıldı – yıl kuralı** · Han, "An Efficient Deep Learning Framework for Intelligent Energy Management in IoT Networks," 2021

- doi: [10.1109/JIOT.2020.3013306](https://doi.org/10.1109/JIOT.2020.3013306) · durum: dogrulandi · özet kaynağı: abstract
- Nesnelerin interneti ağlarında uç cihazlarda çalışan, dizi öğrenmeye dayalı hafif bir kısa vadeli enerji tahmin çerçevesi önerir ve normalizasyon tekniği seçimini inceler. Okunabilen özette sayısal sonuç yoktur. Hesaplama maliyeti tartışması için ikincil kaynak.

~~**LT18**~~ **⊘ çıkarıldı – yıl kuralı** · Hora, "Long Short-Term Memory Network-Based Metaheuristic for Effective Electric Energy Consumption Prediction," 2021

- doi: [10.3390/app112311263](https://doi.org/10.3390/app112311263) · durum: dogrulandi · özet kaynağı: abstract
- LSTM hiperparametrelerini Kelebek Optimizasyon Algoritması ile seçen bir yöntem önerir; IHEPC ve AEP verilerinde min-max ve standart ölçekleme ile değerlendirir. Okunabilen özette sayısal sonuç kesik. Hiperparametre aramasında farklı yaklaşım (bizde Optuna) örneği.

~~**LT19**~~ **⊘ çıkarıldı – yıl kuralı** · Syed, "Household-Level Energy Forecasting in Smart Buildings Using a Novel Hybrid Deep Learning Model," 2021

- doi: [10.1109/ACCESS.2021.3061370](https://doi.org/10.1109/ACCESS.2021.3061370) · durum: dogrulandi · özet kaynağı: abstract
- Akıllı binalarda tüketim tahmini için tek yönlü LSTM'yi çift yönlü LSTM üzerine istifleyen hibrit bir model önerir; ön işlemede gecikme öznitelikleri eklenir ve iki kıyas verisinde değerlendirilir. Okunabilen özette sayısal sonuç yoktur. Hane düzeyi derin tahmin örneği.

**LT20** · M. Abdel-Basset, H. Hawash, K. Sallam, S. S. Askar, and M. Abouhawwash, "STLF-Net: Two-stream deep network for short-term load forecasting in residential buildings," *Journal of King Saud University - Computer and Information Sciences*, vol. 34, no. 7, pp. 4296–4311, 2022, doi: 10.1016/j.jksuci.2022.04.016.

- doi: [10.1016/j.jksuci.2022.04.016](https://doi.org/10.1016/j.jksuci.2022.04.016) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Konut binalarında kısa vadeli yük tahmini için iki akışlı STLF-Net önerir: bir akış GRU ile uzun vadeli, diğeri kısa vadeli ve konumsal örüntüleri öğrenir. Okunabilen özette sayısal sonuç kesik. Literatür taramamızda yalnız 1 saat ufkun ufuk farkı örneğidir.

**LT21** · M. F. Alsharekh, S. Habib, D. A. Dewi, W. Albattah, M. Islam, and S. Albahli, "Improving the Efficiency of Multistep Short-Term Electricity Load Forecasting via R-CNN with ML-LSTM," *Sensors*, vol. 22, no. 18, Art. no. 6913, 2022, doi: 10.3390/s22186913.

- doi: [10.3390/s22186913](https://doi.org/10.3390/s22186913) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Artık bağlantılı CNN ile çok katmanlı LSTM'yi (R-CNN + ML-LSTM) birleştiren çok adımlı kısa vadeli yük tahmin modeli önerir; konut (IHEPC) ve ticari (PJM) verilerinde temel modellere göre hatayı belirgin azalttığını bildirir. 16 önceki çalışmanın sonuçlarını tek tabloda toplaması nedeniyle literatür karşılaştırma tablomuzun kaynağıdır.

**LT22** · Z. A. Khan *et al.*, "Efficient Short-Term Electricity Load Forecasting for Effective Energy Management," *Sustainable Energy Technologies and Assessments*, vol. 53, Art. no. 102337, 2022, doi: 10.1016/j.seta.2022.102337.

- doi: [10.1016/j.seta.2022.102337](https://doi.org/10.1016/j.seta.2022.102337) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Etkin kısa vadeli yük tahmini; literatür taramasındaki IHEPC çalışmalarından.

**LT23** · O. Jogunola *et al.*, "CBLSTM-AE: A Hybrid Deep Learning Framework for Predicting Energy Consumption," *Energies*, vol. 15, no. 3, Art. no. 810, 2022, doi: 10.3390/en15030810.

- doi: [10.3390/en15030810](https://doi.org/10.3390/en15030810) · durum: dogrulandi · özet kaynağı: Crossref özeti
- CNN, otokodlayıcı-BLSTM ve LSTM'den oluşan CBLSTM-AE çerçevesini önerir; IHEPC ile Kanada ve İngiltere bina verilerinde EECP-CBL ve sade LSTM'ye göre hesaplama süresinde %56 ve %75,2, MSE'de %80 ve %98,7 iyileşme bildirir. Ölçek ve bölme özette belirsiz. Hibrit otokodlayıcılı tahmin örneği.

**LT24** · L. Cascone, S. Sadiq, S. Ullah, S. Mirjalili, H. U. R. Siddiqui, and M. Umer, "Predicting Household Electric Power Consumption Using Multi-step Time Series with Convolutional LSTM," *Big Data Research*, vol. 31, Art. no. 100360, 2023, doi: 10.1016/j.bdr.2022.100360.

- doi: [10.1016/j.bdr.2022.100360](https://doi.org/10.1016/j.bdr.2022.100360) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: IHEPC'de ConvLSTM ile çok adımlı tahmin; literatür taramasında yıl 'doğrulanmalı' notu vardı, Crossref kaydı yılı veriyor.

**LT25** · D. G. da Silva and A. A. d. M. Meneses, "Comparing Long Short-Term Memory (LSTM) and bidirectional LSTM deep neural networks for power consumption prediction," *Energy Reports*, vol. 10, pp. 3315–3334, 2023, doi: 10.1016/j.egyr.2023.09.175.

- doi: [10.1016/j.egyr.2023.09.175](https://doi.org/10.1016/j.egyr.2023.09.175) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Tek değişkenli kısa vadeli tahminde LSTM ile çift yönlü LSTM'yi dört veri setinde (Fransa hanesi dahil) zaman serisi çapraz doğrulamasıyla karşılaştırır; Friedman testiyle BLSTM'nin anlamlı biçimde daha iyi olduğunu (p = 0,0455) bildirir. Model farklarını istatistiksel testle sınaması, bizim seed bazlı gürültü kuralımızla tartışılabilir.

**LT26** · R. Gonçalves, V. M. Ribeiro, and F. L. Pereira, "Variable Split Convolutional Attention: A novel Deep Learning model applied to the household electric power consumption," *Energy*, vol. 274, Art. no. 127321, 2023, doi: 10.1016/j.energy.2023.127321.

- doi: [10.1016/j.energy.2023.127321](https://doi.org/10.1016/j.energy.2023.127321) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- ConvLSTM'ye değişken bazında bölen, gün döngüsünü kullanan ve nedensel dolgu (causal padding) uygulayan yeni bir dikkat mekanizması ekler; UCI hane verisinde en düşük hatayı bildirir. Sayılar özette yoktur. Nedensel dolgu, bizim sızıntı önlemleriyle birlikte tartışılabilir.

~~**LT27**~~ **⊘ çıkarıldı – yıl kuralı** · Rajabi, "Deep Learning Based Forecasting of Individual Residential Loads Using Recurrence Plots," 2019

- doi: [10.1109/PTC.2019.8810899](https://doi.org/10.1109/PTC.2019.8810899) · durum: dogrulandi · özet kaynağı: abstract
- Tek hane tüketimini tekrarlama grafikleri (recurrence plot) ve 2B CNN ile tahmin eder; 1B CNN, SVM ve YSA ile karşılaştırır. Tek hane yükünün toplulaştırılmış yüke göre çok daha oynak olduğunu vurgular. Hane–şebeke karşılaştırmamızın gerekçesi için destekleyici kaynak.

~~**LT28**~~ **⊘ çıkarıldı – yıl kuralı** · Estebsari, "Single Residential Load Forecasting Using Deep Learning and Image Encoding Techniques," 2020

- doi: [10.3390/electronics9010068](https://doi.org/10.3390/electronics9010068) · durum: dogrulandi · özet kaynağı: abstract
- Tek konut yükü tahmini için zaman serisini görüntüye kodlayan teknikler ile CNN'i birleştirir ve farklı kodlamaları SVM vb. ile karşılaştırır; tek hane yükünün oynaklığı nedeniyle doğruluğun toplulaştırılmış yüke göre düşük olduğunu vurgular. Hane düzeyi tahminin zorluğuna kaynak.

~~**LT29**~~ **⊘ çıkarıldı – yıl kuralı** · Alden, "LSTM Forecasts for Smart Home Electricity Usage," 2020

- doi: [10.1109/ICRERA49962.2020.9242804](https://doi.org/10.1109/ICRERA49962.2020.9242804) · durum: dogrulandi · özet kaynağı: abstract
- Dört akıllı ev veri setinde LSTM'nin saatlik (24, 6, 1 saat) ve günlük (7, 1 gün) ufuklardaki başarısını inceler; günlük ufuklarda bazı verilerde iyi, 24/6/1 saatlik bireysel ufuklarda ise tatmin edici olmadığını bulur. Tek hanede 24 saatlik tahminin zorluğunu destekler.

**LT30** · A. M. Qarni, I. U. Haq, A. Iqbal, and S. M. Elkhider, "MCV-PatchTST: multi-scale cross-variate patch transformers for household short-term load forecasting," *Scientific Reports*, vol. 16, no. 1, Art. no. 37378, 2026, doi: 10.1038/s41598-026-67495-w.

- doi: [10.1038/s41598-026-67495-w](https://doi.org/10.1038/s41598-026-67495-w) · durum: dogrulandi · özet kaynağı: Crossref özeti
- PatchTST'yi çok ölçekli yama ayrıştırması, değişkenler arası dikkat ve öğrenilebilir küresel konum kodlamasıyla genişleten MCV-PatchTST'yi önerir; UCI IHEPC'de saatlik/günlük/haftalık çözünürlükte PatchTST'ye göre %10–17 daha düşük MAE bildirir. Güncel Transformer çizgisi ve gelecek çalışma (PatchTST referansı) için kaynak.

**LT31** · E. A. Abbas, R. Alubady, A. Sahi, and M. Diykh, "A Hybrid CNN–Transformer Deep Learning Model for Household Electric Energy Consumption Forecasting," *International Journal of Energy Research*, vol. 2026, no. 1, Art. no. 3999444, 2026, doi: 10.1155/er/3999444.

- doi: [10.1155/er/3999444](https://doi.org/10.1155/er/3999444) · durum: dogrulandi · özet kaynağı: Crossref özeti
- CNN ön uç ile Transformer kodlayıcıyı birleştiren hibrit modeli AMPds2 ve IHEPC verilerinde dakikalık, saatlik, günlük ve haftalık ufuklarda değerlendirir; temel modellerden düşük MSE/RMSE/MAE/MAPE bildirir. Ölçek ve bölme özetten çıkarılamaz. Transformer tabanlı hane tahmini örneği.

**LT32** · B. Hanna, G. Xu, X. Wang, and J. Hossain, "A systematic comparison of machine learning models for missing value imputation in household electricity consumption data," *Scientific Reports*, vol. 16, no. 1, Art. no. 26698, 2026, doi: 10.1038/s41598-026-51159-w.

- doi: [10.1038/s41598-026-51159-w](https://doi.org/10.1038/s41598-026-51159-w) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Hane elektrik tüketimi serilerinde eksik değer doldurma için 30 makine öğrenmesi modelini karşılaştırır; ağaç toplulukları (Extra Trees MAE 0,0474 kW) en iyi sonucu verir, kademeli hibrit çerçeve MAE 0,0468 kW'a iner. Bizim basit eksik saat doldurma kararımızın (interpolasyon + hafta önce) alternatifi olarak anılır.

## IHEPC üzerinde anomali / aykırı değer

**LT33** · J. Zhang, H. Zhang, S. Ding, and X. Zhang, "Power Consumption Predicting and Anomaly Detection Based on Transformer and K-Means," *Frontiers in Energy Research*, vol. 9, Art. no. 779587, 2021, doi: 10.3389/fenrg.2021.779587.

- doi: [10.3389/fenrg.2021.779587](https://doi.org/10.3389/fenrg.2021.779587) · durum: dogrulandi · karar: yalnız Plandan sapmalar bölümünde · özet kaynağı: Crossref özeti
- Transformer ile bir sonraki saatin tüketimini tahmin edip K-means ile sonucu iyileştirir ve tahmin ile gözlem farkına göre anomali tespit eder; gerçek saatlik veride LSTM'den iyi olduğunu bildirir. Tahmin artığına dayalı anomali tespiti (A3) ile en yakın çalışmadır; öneri formundaki aday yöntem 1'in kaynağıdır.

**LT34** · K. Kea, Y. Han, and T.-K. Kim, "Enhancing anomaly detection in distributed power systems using autoencoder-based federated learning," *PLOS ONE*, vol. 18, no. 8, Art. no. e0290337, 2023, doi: 10.1371/journal.pone.0290337.

- doi: [10.1371/journal.pone.0290337](https://doi.org/10.1371/journal.pone.0290337) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Otokodlayıcı ile federe öğrenmeyi birleştirerek dağıtık güç sistemlerinde (IoT cihazları) anormal tüketimi, verileri merkezde toplamadan tespit eden bir yöntem önerir. Okunabilen özette sayısal sonuç kesik. Literatür taramamızda bu çalışmanın test etiketlerini değerleri ikiye katlayarak ürettiği ve eğitim verisini de içeren küme üzerinde değerlendirdiği tam metinden not edilmiştir; öneri formundaki POT eşikleme fikrinin kaynağıdır.

**LT35** · T. Mathonsi and T. L. v. Zyl, "Multivariate anomaly detection based on prediction intervals constructed using deep learning," *Neural Computing and Applications*, vol. 37, no. 2, pp. 707–721, 2025, doi: 10.1007/s00521-021-06697-x.

- doi: [10.1007/s00521-021-06697-x](https://doi.org/10.1007/s00521-021-06697-x) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Tahmin aralığına dayalı anomali tespiti; öneri formundaki aday yöntem 4'ün (tahmin aralığı) kaynağı. Literatür taramasında tam metin (ar5iv) okunmuştu.

**LT36** · I. Amalou, N. Mouhni, and A. Abdali, "Kernel Function Selection for FISVDD Applied to Outliers Detection Application for Energy Time Series Datasets," *Electric Power Components and Systems*, vol. 53, no. 19, pp. 2460–2475, 2025, doi: 10.1080/15325008.2024.2350058.

- doi: [10.1080/15325008.2024.2350058](https://doi.org/10.1080/15325008.2024.2350058) · durum: duzeltildi · özet kaynağı: OpenAlex özeti
- Enerji zaman serilerinde çevrimiçi aykırı değer tespiti için FISVDD algoritmasında çekirdek fonksiyonu seçiminin etkisini, şebeke kararlılığı benzetim verisi ve IHEPC üzerinde inceler. Okunabilen özette sayısal sonuç kesik. Aykırı değerleri tahmin öncesi silme yaklaşımının örneği; bizim anomaliyi ayrı bir görev olarak tutma kararımızla karşılaştırılır.

## Toplulaştırma ve hane düzeyi tahmin

~~**LT37**~~ **⊘ çıkarıldı – yıl kuralı** · Humeau, "Electricity load forecasting for residential customers: Exploiting aggregation and correlation between households," 2013

- doi: [10.1109/SustainIT.2013.6685208](https://doi.org/10.1109/SustainIT.2013.6685208) · durum: dogrulandi · özet kaynağı: abstract
- Hane ve semt (yüzlerce hane) ölçeğinde SVR ve MLP ile tüketim tahminini inceler; hane düzeyi tüketimin iletim/dağıtım düzeyine göre çok daha düzensiz olduğunu vurgular, seriler arası ilişkileri ve hane kümelemesini kullanır. Hane ve şebeke karşılaştırmamızın (toplulaştırma etkisi) literatür dayanağıdır.

~~**LT38**~~ **⊘ çıkarıldı – yıl kuralı** · Sevlian, "A scaling law for short term load forecasting on varying levels of aggregation," 2018

- doi: [10.1016/j.ijepes.2017.10.032](https://doi.org/10.1016/j.ijepes.2017.10.032) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Toplulaştırma düzeyine göre kısa vadeli yük tahmini hatasının ölçekleme yasası; hane–şebeke karşılaştırmamızın dayanağı.

~~**LT39**~~ **⊘ çıkarıldı – yıl kuralı** · S. Haben, S. Arora, G. Giasemidis, M. Voss, and D. Vukadinović Greetham, "Review of low voltage load forecasting: Methods, applications, and recommendations," *Applied Energy*, vol. 304, Art. no. 117798, 2021, doi: 10.1016/j.apenergy.2021.117798.

- doi: [10.1016/j.apenergy.2021.117798](https://doi.org/10.1016/j.apenergy.2021.117798) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Alçak gerilim (hane, trafo) düzeyi yük tahmini derlemesi; toplulaştırma tartışması için.

~~**LT40**~~ **⊘ çıkarıldı – yıl kuralı** · W. Kong, Z. Y. Dong, Y. Jia, D. J. Hill, Y. Xu, and Y. Zhang, "Short-Term Residential Load Forecasting Based on LSTM Recurrent Neural Network," *IEEE Transactions on Smart Grid*, vol. 10, no. 1, pp. 841–851, 2019, doi: 10.1109/TSG.2017.2753802.

- doi: [10.1109/TSG.2017.2753802](https://doi.org/10.1109/TSG.2017.2753802) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Tek bir enerji kullanıcısının kısa vadeli yükünü tahmin etmek için LSTM tabanlı bir çerçeve önerir; gerçek konut akıllı sayaç verisinde farklı kıyas yöntemlerinden daha iyi sonuç bildirir. Farklı bir veri seti kullanır; hane düzeyinde LSTM'nin genel kaynağıdır (F5).

**YN23** · A. Shaqour, T. Ono, A. Hagishima, and H. Farzaneh, "Electrical demand aggregation effects on the performance of deep learning-based short-term load forecasting of a residential building," *Energy and AI*, vol. 8, Art. no. 100141, 2022, doi: 10.1016/j.egyai.2022.100141.

- doi: [10.1016/j.egyai.2022.100141](https://doi.org/10.1016/j.egyai.2022.100141) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Japonya Osaka'daki 479 konutun verisiyle beş toplulaştırma düzeyinde (3, 10, 30, 100 ve 479 konut) beş derin öğrenme yöntemiyle kısa vadeli yük tahminini inceler; en yüksek toplulaştırmada MAPE'nin ülke düzeyine yakın (%2,47–3,31) olduğunu, düşük toplulaştırmada hatanın belirgin arttığını bildirir. Hane–şebeke karşılaştırmamızın (toplulaştırma etkisi) 2022 sonrası literatür dayanağıdır.

## Değerlendirme yöntemi

**LT41** · H. Hewamalage, K. Ackermann, and C. Bergmeir, "Forecast evaluation for data scientists: common pitfalls and best practices," *Data Mining and Knowledge Discovery*, vol. 37, no. 2, pp. 788–832, 2023, doi: 10.1007/s10618-022-00894-5.

- doi: [10.1007/s10618-022-00894-5](https://doi.org/10.1007/s10618-022-00894-5) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Makine öğrenmesi araştırmacılarının zaman serisi tahmininde sık yaptığı değerlendirme hatalarını (uygunsuz bölme, ölçek, naif referans eksikliği vb.) ve iyi uygulamaları öğretici biçimde derler; hatalı değerlendirmenin rekabetçi olmayan yöntemleri rekabetçi gösterebildiğini vurgular. Kronolojik bölme, kW ölçeğinde metrik ve naif referans kararlarımızın dayanağıdır.

~~**LT42**~~ **⊘ çıkarıldı – yıl kuralı** · Bergmeir, "On the use of cross-validation for time series predictor evaluation," 2012

- doi: [10.1016/j.ins.2011.12.028](https://doi.org/10.1016/j.ins.2011.12.028) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Zaman serisi tahmininde çapraz doğrulamanın kullanımı; k-katlı CV eleştirimizin kaynağı.

**LT43** · C. Bergmeir, R. J. Hyndman, and B. Koo, "A note on the validity of cross-validation for evaluating autoregressive time series prediction," *Computational Statistics &amp; Data Analysis*, vol. 120, pp. 70–83, 2018, doi: 10.1016/j.csda.2017.11.003.

- doi: [10.1016/j.csda.2017.11.003](https://doi.org/10.1016/j.csda.2017.11.003) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Otoregresif zaman serisi tahmininde çapraz doğrulamanın geçerliliği (nüanslı görüş); bölme tartışması için.

**LT44** · R. J. Hyndman and A. B. Koehler, "Another look at measures of forecast accuracy," *International Journal of Forecasting*, vol. 22, no. 4, pp. 679–688, 2006, doi: 10.1016/j.ijforecast.2006.03.001.

- doi: [10.1016/j.ijforecast.2006.03.001](https://doi.org/10.1016/j.ijforecast.2006.03.001) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: MAPE'nin sıfıra yakın değerlerde bozulması; MAPE*'yı yalnız y > 0,1 kW için hesaplama kararımızın kaynağı.

**LT45** · S. Kim, K. Choi, H.-S. Choi, B. Lee, and S. Yoon, "Towards a Rigorous Evaluation of Time-Series Anomaly Detection," *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 36, no. 7, pp. 7194–7201, 2022, doi: 10.1609/aaai.v36i7.20680.

- doi: [10.1609/aaai.v36i7.20680](https://doi.org/10.1609/aaai.v36i7.20680) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Zaman serisi anomali tespitinde yaygın 'point adjustment' (PA) değerlendirmesinin performansı abarttığını; rastgele bir skorun bile PA ile en iyi yöntem gibi görünebildiğini kuramsal ve deneysel olarak gösterir. Eğitilmemiş bir modelin PA olmadan da mevcut yöntemlerle benzer sonuç verdiğini bulur ve yeni bir değerlendirme önerir. Point-adjust uygulamayıp olay F1'i ayrı raporlama kararımızın dayanağıdır.

**LT46** · R. Wu and E. J. Keogh, "Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress," *IEEE Transactions on Knowledge and Data Engineering*, vol. 35, no. 3, pp. 2421–2429, 2023, doi: 10.1109/TKDE.2021.3112126.

- doi: [10.1109/TKDE.2021.3112126](https://doi.org/10.1109/TKDE.2021.3112126) · durum: duzeltildi · özet kaynağı: OpenAlex özeti
- Yahoo, Numenta, NASA gibi yaygın zaman serisi anomali kıyas kümelerindeki örneklerin çoğunun dört kusurdan en az birini taşıdığını (ör. tek satırlık kuralla bulunabilen 'önemsiz' anomaliler) ve bu yüzden son yıllardaki ilerlemenin bir kısmının yanılsama olabileceğini savunur; UCR Anomaly Archive'ı sunar. Kolay sentetik enjeksiyon eleştirimizin kaynağıdır.

**LT47** · A. Zeng, M. Chen, L. Zhang, and Q. Xu, "Are Transformers Effective for Time Series Forecasting?," *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 37, no. 9, pp. 11121–11128, 2023, doi: 10.1609/aaai.v37i9.26317.

- doi: [10.1609/aaai.v37i9.26317](https://doi.org/10.1609/aaai.v37i9.26317) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Uzun ufuklu zaman serisi tahmininde Transformer modellerinin etkinliğini sorgular; tek katmanlı doğrusal modellerin (LTSF-Linear) dokuz gerçek veri setinin hepsinde Transformer tabanlı modelleri çoğu zaman büyük farkla geçtiğini gösterir. Bizde Ridge ve XGBoost gibi basit/klasik modellerin güçlü çıkmasının literatür bağlamıdır.

~~**LT48**~~ **⊘ çıkarıldı – yıl kuralı** · Hong, "Probabilistic electric load forecasting: A tutorial review," 2016

- doi: [10.1016/j.ijforecast.2015.11.011](https://doi.org/10.1016/j.ijforecast.2015.11.011) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Olasılıksal yük tahmini derlemesi; gelecek çalışma (olasılıksal tahmin) için kaynak.

## Temel modeller ve anomali yöntemleri

**LT49** · S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735.

- doi: [10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Tekrarlayan ağlarda azalan hata geri akışı sorununu sabit hata döngüsü (constant error carousel) ve çarpımsal kapılarla çözen LSTM'yi tanıtır; LSTM'nin 1000'den fazla zaman adımlık gecikmeleri öğrenebildiğini ve önceki yöntemlerden daha hızlı öğrendiğini gösterir. LSTM, GRU ve Seq2Seq modellerimizin temel kaynağıdır.

**LT50** · K. Cho *et al.*, "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation," in *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2014, pp. 1724–1734, doi: 10.3115/v1/D14-1179.

- doi: [10.3115/v1/D14-1179](https://doi.org/10.3115/v1/D14-1179) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Bir dizi diziyi sabit uzunluklu vektöre kodlayan ve başka bir diziyi çözen iki RNN'den oluşan kodlayıcı–çözücü modelini önerir; istatistiksel makine çevirisinde katkı sağladığını gösterir. GRU birimi de bu çalışmada tanıtılmıştır. Seq2Seq-LSTM (F10) ve GRU (F6, L2) modellerimizin temel kaynağıdır.

~~**LT51**~~ **⊘ çıkarıldı – yıl kuralı** · Chandola, "Anomaly detection: A survey," 2009

- doi: [10.1145/1541880.1541882](https://doi.org/10.1145/1541880.1541882) · durum: dogrulandi · özet kaynağı: abstract
- Anomali tespiti tekniklerini dayandıkları yaklaşıma göre sınıflandıran ve her sınıfın varsayımlarını, temel tekniğini ve varyantlarını özetleyen kapsamlı bir derlemedir. Anomali tanımı ve yöntem sınıflandırmamızın (istatistiksel, yeniden yapılandırma, tahmin tabanlı) genel kaynağıdır.

**LT52** · F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," in *2008 Eighth IEEE International Conference on Data Mining*, 2008, pp. 413–422, doi: 10.1109/ICDM.2008.17.

- doi: [10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Normal örneklerin profilini çıkarmak yerine anomalileri doğrudan yalıtan Isolation Forest'ı önerir; alt örneklemeyle doğrusal zaman karmaşıklığı ve düşük bellek sağlar, AUC ve süre bakımından ORCA, LOF ve rastgele ormana göre iyi sonuç verir. Hanedeki A1 ve LEAD'deki IF referanslarımızın kaynağıdır.

**LT53** · K. Hundman, V. Constantinou, C. Laporte, I. Colwell, and T. Soderstrom, "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding," in *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery &amp; Data Mining*, 2018, pp. 387–395, doi: 10.1145/3219819.3219845.

- doi: [10.1145/3219819.3219845](https://doi.org/10.1145/3219819.3219845) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Uzay aracı telemetrisinde LSTM tahmin hatalarına dayalı anomali tespiti ve parametrik olmayan dinamik eşikleme önerir; SMAP ve Curiosity (MSL) verilerinde uzman etiketleriyle değerlendirir. Tahmin artığına dayalı dedektörümüzün (A3) yöntemsel öncülüdür.

~~**LT54**~~ **⊘ çıkarıldı – yıl kuralı** · Himeur, "Artificial intelligence based anomaly detection of energy consumption in buildings: A review, current trends and new perspectives," 2021

- doi: [10.1016/j.apenergy.2021.116601](https://doi.org/10.1016/j.apenergy.2021.116601) · durum: dogrulandi · özet kaynağı: abstract
- Binalarda enerji tüketimi anomali tespiti için yapay zekâ tabanlı yöntemleri; algoritma, öznitelik çıkarma, tespit düzeyi, hesaplama platformu ve uygulama senaryosuna göre sınıflandıran kapsamlı bir derlemedir. Bina enerji anomali literatürünün genel çerçevesi için kaynak.

## ELD / uzun ufuk kıyas çalışmaları

~~**LT55**~~ **⊘ çıkarıldı – yıl kuralı** · Lai, "Modeling Long- and Short-Term Temporal Patterns with Deep Neural Networks," 2018

- doi: [10.1145/3209978.3210006](https://doi.org/10.1145/3209978.3210006) · durum: dogrulandi · özet kaynağı: abstract
- Kısa vadeli yerel bağımlılıkları CNN, uzun vadeli örüntüleri RNN ile yakalayan ve ölçek duyarsızlığı için otoregresif bileşen ekleyen LSTNet'i önerir; elektrik tüketimi dahil gerçek verilerde temel yöntemlerden belirgin iyileşme bildirir. ELD verisinin 'Electricity' kıyas kümesine dönüşmesinin kaynağıdır.

~~**LT56**~~ **⊘ çıkarıldı – yıl kuralı** · Zhou, "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting," 2021

- doi: [10.1609/aaai.v35i12.17325](https://doi.org/10.1609/aaai.v35i12.17325) · durum: dogrulandi · özet kaynağı: abstract
- Uzun dizili zaman serisi tahmini için ProbSparse öz-dikkat (O(L log L)), dikkat damıtma ve üretken çözücü içeren Informer modelini önerir. ELD tabanlı 'Electricity' kıyas kümesini kullanan uzun ufuklu çalışmaların örneğidir; bizim 160 müşteri toplamı kullanımımız bu kıyasla doğrudan karşılaştırılamaz.

**LT57** · Y. Nie, N. H. Nguyen, P. Sinthong, and J. Kalagnanam, "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers," arXiv:2211.14730, 2022, doi: 10.48550/arXiv.2211.14730.

- doi: [10.48550/arXiv.2211.14730](https://doi.org/10.48550/arXiv.2211.14730) · durum: duzeltildi · özet kaynağı: DataCite açıklaması
- Zaman serisini yamalara bölüp Transformer'a jeton olarak veren ve kanalları bağımsız işleyen PatchTST'yi önerir; uzun ufuklu tahminde önceki Transformer modellerinden belirgin iyileşme bildirir. Gelecek çalışma olarak PatchTST referansı ve MCV-PatchTST ile bağlantı için kaynak (künye arXiv sürümüdür; ICLR 2023 bildirisi DOI'siz).

## LEAD1.0 ve ASHRAE GEP III

**LD1** · M. Gulati and P. Arjunan, "LEAD1.0: a large-scale annotated dataset for energy anomaly detection in commercial buildings," in *Proceedings of the Thirteenth ACM International Conference on Future Energy Systems*, 2022, pp. 485–488, doi: 10.1145/3538637.3539761.

- doi: [10.1145/3538637.3539761](https://doi.org/10.1145/3538637.3539761) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- ASHRAE GEP III verisinden 1.413 akıllı elektrik sayacının bir yıllık serisini elle etiketleyerek LEAD1.0 veri setini yayımlar ve sekiz güncel anomali tespit yöntemini bu veride karşılaştırır. Gerçek etiketli ek doğrulama veri setimizin (LEAD) birincil kaynağıdır.

**LD2** · C. Fu, P. Arjunan, and C. Miller, "Trimming outliers using trees: winning solution of the large-scale energy anomaly detection (LEAD) competition," in *Proceedings of the 9th ACM International Conference on Systems for Energy-Efficient Buildings, Cities, and Transportation*, 2022, pp. 456–461, doi: 10.1145/3563357.3566147.

- doi: [10.1145/3563357.3566147](https://doi.org/10.1145/3563357.3566147) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Kaggle LEAD yarışmasının birinci çözümünü anlatır: 200 etiketli bina ile eğitilip 206 görülmemiş binada değerlendirilen ağaç tabanlı denetimli sınıflandırıcı, özel liderlik tablosunda ROC-AUC 0,9866 elde eder. LEAD literatür kıyasımızın (G23) üst referansıdır; koşulları farklıdır (gizli test, nedensellik kısıtı yok).

**LD5** · B. Hela, P. P. Handigol, and P. Arjunan, "Are Time Series Foundation models good for Energy Anomaly Detection?," in *Proceedings of the 16th ACM International Conference on Future and Sustainable Energy Systems*, 2025, pp. 656–665, doi: 10.1145/3679240.3734633.

- doi: [10.1145/3679240.3734633](https://doi.org/10.1145/3679240.3734633) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Büyük ölçekli zaman serisi verisiyle önceden eğitilmiş temel modellerin (foundation models) bina enerji anomali tespitinde geleneksel yöntemlere göre ne kadar iyi olduğunu sorgular. Okunabilen özette sonuç yoktur. LEAD üzerindeki güncel çalışmaların ve gelecek çalışma yönünün örneği.

**LD6** · C. Miller *et al.*, "The ASHRAE Great Energy Predictor III competition: Overview and results," *Science and Technology for the Built Environment*, vol. 26, no. 10, pp. 1427–1447, 2020, doi: 10.1080/23744731.2020.1795514.

- doi: [10.1080/23744731.2020.1795514](https://doi.org/10.1080/23744731.2020.1795514) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- 2019'daki ASHRAE GEP III Kaggle yarışmasını özetler: 1.448 binanın 2.380 sayacından 20 milyondan fazla eğitim noktası, 3.614 takım; kazanan iş akışları ve çıkarılan dersler. LEAD veri setinin kaynağı olan yarışmanın birincil referansıdır.

**LD7** · C. Miller *et al.*, "The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition," *Scientific Data*, vol. 7, no. 1, Art. no. 368, 2020, doi: 10.1038/s41597-020-00712-x.

- doi: [10.1038/s41597-020-00712-x](https://doi.org/10.1038/s41597-020-00712-x) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Kuzey Amerika ve Avrupa'daki 19 siteden 1.636 konut dışı binanın 3.053 sayacına ait iki yıllık (2016–2017) saatlik veriyi (Building Data Genome 2) ve meta verileri tanıtır; GEP III yarışmasında kullanılan veridir. LEAD binalarının ve site bilgisinin kaynağıdır.

**LD8** · T. Abiodun and P. Olukanmi, "Performance Evaluation of Machine Learning Models for Anomaly Detection in Energy Usage Data," in *2025 33rd Southern African Universities Power Engineering Conference (SAUPEC)*, 2025, pp. 1–6, doi: 10.1109/SAUPEC65723.2025.10944339.

- doi: [10.1109/SAUPEC65723.2025.10944339](https://doi.org/10.1109/SAUPEC65723.2025.10944339) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- LEAD1.0 üzerinde lojistik regresyon, rastgele orman, XGBoost, kNN ve Extra Trees sınıflandırıcılarını karşılaştırır; XGBoost'un ROC-AUC 0,99 ve recall 0,83 ile en iyi olduğunu bildirir. Bölme ve nedensellik koşulları özette verilmediği için bizim sonuçlarımızla doğrudan kıyaslanamaz.

**LD9** · B. N. Cansever and M. Z. Konyar, "A clustering-based supervised approach for anomaly detection in building energy consumption," *E3S Web of Conferences*, vol. 727, Art. no. 02012, 2026, doi: 10.1051/e3sconf/202672702012.

- doi: [10.1051/e3sconf/202672702012](https://doi.org/10.1051/e3sconf/202672702012) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Binaları tüketim desenine göre K-means ile kümeleyip her kümede ayrı anomali modeli (IF, LOF, XGBoost, rastgele orman, LightGBM) eğiten bir yaklaşım önerir; LEAD 1.0'da küresel modelin en yüksek F1'i 0,572 iken kümeye dayalı yaklaşımın 0,903'e çıktığını bildirir. Bina heterojenliği tartışmamız için kaynak; koşul farkları belirtilmeli.

**LD10** · M. Almadani, S. Atalla, Y. Himeur, H. Alkhazaleh, W. Mansoor, and A. Amira, "Context-Aware Transformer for Supervised Anomaly Detection in Smart Building Energy Consumption," in *2026 IEEE International Conference on Consumer Electronics (ICCE)*, 2026, pp. 1–5, doi: 10.1109/ICCE67443.2026.11449641.

- doi: [10.1109/ICCE67443.2026.11449641](https://doi.org/10.1109/ICCE67443.2026.11449641) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Enerji ve hava serilerini bina bağlamıyla (site, kullanım türü) koşullayan çift başlı bağlam geçitli Transformer (DH–CGT) önerir; LEAD-1.0 ile hizalı veride ortalama ROC-AUC 0,958 ve AUPRC 0,802 bildirir. Sinir ağı tabanlı LEAD alternatiflerine örnek; bölme ve nedensellik koşulları ayrıca kontrol edilmeli.

**LD11** · F. O. Nia, S. Salehi, and J. Peeples, "Evaluating GAN-LSTM for Smart Meter Anomaly Detection in Power Systems," arXiv:2601.09701, 2026, doi: 10.48550/arXiv.2601.09701.

- doi: [10.48550/arXiv.2601.09701](https://doi.org/10.48550/arXiv.2601.09701) · durum: dogrulandi · özet kaynağı: DataCite açıklaması
- LEAD verisinde (406 bina) GAN-LSTM çerçevesini istatistiksel, çekirdek tabanlı, yeniden yapılandırma tabanlı ve GAN tabanlı altı temel yöntemle aynı ön işleme ve eşik kuralıyla karşılaştırır; F1 0,89 bildirir. Hakem süzgecinden geçmemiş bir arXiv ön baskısıdır; raporda bu çekinceyle anılmalı.

**LD12** · G. Islavath, K. K. G, A. Kumar, and P. Arjunan, "FM4EAD: Towards Training-Free Energy Anomaly Detection with Large Language Models and Time-Series Foundation Models," in *Proceedings of the 2026 ACM Sustainability Week*, 2026, pp. 433–437, doi: 10.1145/3765611.3815485.

- doi: [10.1145/3765611.3815485](https://doi.org/10.1145/3765611.3815485) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Büyük dil modelleri ve zaman serisi temel modelleriyle etiket ve eğitim gerektirmeyen (sıfır atış) enerji anomali tespiti için FM4EAD çerçevesini önerir; LEAD (406 bina) üzerinde istatistiksel, ML ve derin öğrenme temel yöntemleriyle karşılaştırır ve LLM tabanlı yaklaşımların rekabetçi olduğunu bildirir. Gelecek çalışma yönü için kaynak.

**LD13** · H. Haddad, F. Jerbi, and I. Smaali, "Comparative Analysis of Off-the-Shelf Methods for Energy Consumption Anomaly Detection," in *2024 10th International Conference on Automation, Robotics and Applications (ICARA)*, 2024, pp. 392–396, doi: 10.1109/ICARA60736.2024.10553212.

- doi: [10.1109/ICARA60736.2024.10553212](https://doi.org/10.1109/ICARA60736.2024.10553212) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Bina enerji tüketimi anomali tespitinde 15 hazır denetimli, yarı denetimli ve denetimsiz yöntemi üç açık etiketli veri setinde doğruluk, F1, eğitim ve çıkarım süresiyle karşılaştırır; ön sonuçlar Bagging ve Boosting yöntemlerinin sinir ağlarından iyi olduğunu gösterir. LEAD'de finalin ağaç modeli (LightGBM) olmasını tartışırken destekleyici kaynak.

## Öneri formundaki kaynaklar

**FO1** — LT14 ile aynı kaynak (yukarıda).

**FO2** · K. S. Sudheera, S. R, T. R, V. M. M, and A. G. Kumar, "Residential Load Forecasting based on Deep Neural Network," in *2023 4th International Conference on Innovative Trends in Information Technology (ICITIIT)*, 2023, pp. 1–6, doi: 10.1109/ICITIIT57246.2023.10068706.

- doi: [10.1109/ICITIIT57246.2023.10068706](https://doi.org/10.1109/ICITIIT57246.2023.10068706) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Konut yükü tahmininde LSTM, CNN, yığılmış LSTM ve CNN-LSTM gibi çok değişkenli çok adımlı derin ağları karşılaştırır; hafta içi, hafta sonu, tatil ve kapanma dönemlerine göre kümeleme ve PCA uygular, en iyi modelin geri beslemeli çok değişkenli LSTM olduğunu bildirir. Öneri formunda konut yükü tahmininde tekrarlayan ağların uygunluğu için atıf yapılan kaynaktır.

**FO3** — LT35 ile aynı kaynak (yukarıda).

**FO4** · S. Schmidl, P. Wenig, and T. Papenbrock, "Anomaly detection in time series: a comprehensive evaluation," *Proceedings of the VLDB Endowment*, vol. 15, no. 9, pp. 1779–1797, 2022, doi: 10.14778/3538598.3538602.

- doi: [10.14778/3538598.3538602](https://doi.org/10.14778/3538598.3538602) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Zaman serisi anomali tespit algoritmalarının çoğunu ortak bir çerçevede sistematik olarak değerlendiren kapsamlı bir karşılaştırma çalışmasıdır; farklı topluluklarda bağımsız geliştirilen yöntemlerin tek çatı altında kıyaslanmadığını vurgular. Öneri formunda LSTM-AE ve Isolation Forest için atıf yapılmıştır; yöntem seçiminde ve değerlendirme tasarımında genel kaynak.

**FO5** — LT45 ile aynı kaynak (yukarıda).

**FO6** · L. Semmelmann, S. Henni, and C. Weinhardt, "Load forecasting for energy communities: a novel LSTM-XGBoost hybrid model based on smart meter data," *Energy Informatics*, vol. 5, no. S1, Art. no. 24, 2022, doi: 10.1186/s42162-022-00212-9.

- doi: [10.1186/s42162-022-00212-9](https://doi.org/10.1186/s42162-022-00212-9) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Enerji toplulukları için gün öncesi yük tahmininde genel yük desenini çift yönlü LSTM, tepe yükleri XGBoost ile ayrı tahmin edip birleştiren hibrit bir model önerir; standart yük profillerine ve LSTM'ye göre daha iyi sonuç ve hane akıllı sayaç verisinin girdi olarak katkısını bildirir. Öneri formunda XGBoost referansının gerekçesi olarak atıf yapılmıştır.

**FO7** — LT41 ile aynı kaynak (yukarıda).

**FO8** · D. Yıldırım and Ş. Altın, "Enerji Tüketiminde Anomali Tespiti ve Kısa Vadeli Talep Tahmini," proje kaynak kodu ve deney kayıtları, GitHub, 2026. [Online]. Available: https://github.com/sseydaltin/Enerji-Tuketiminde-Anomali-Tespiti-ve-Kisa-Vadeli-Talep-Tahmini (Erişim: 2026-11-28)

- URL: https://github.com/sseydaltin/Enerji-Tuketiminde-Anomali-Tespiti-ve-Kisa-Vadeli-Talep-Tahmini (erişim 2026-11-28) · durum: url_dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Projemizin kaynak kodu ve deney kayıtları (bu repo).

**FO9** — LT34 ile aynı kaynak (yukarıda).

## Yeni adaylar (2022–2026)

**YN01** · M. Abumohsen, A. Y. Owda, and M. Owda, "Electrical Load Forecasting Using LSTM, GRU, and RNN Algorithms," *Energies*, vol. 16, no. 5, Art. no. 2283, 2023, doi: 10.3390/en16052283.

- doi: [10.3390/en16052283](https://doi.org/10.3390/en16052283) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Bir elektrik şirketinin yük ölçümleriyle LSTM, GRU ve basit RNN'yi karşılaştırır; GRU'nun en düşük hatayı verdiğini bildirir. Veri seti ve ufuk bizimkinden farklıdır. LSTM–GRU karşılaştırmamız (AS2) için güncel bir karşı örnek/bağlam kaynağı.

**YN02** · A. L’Heureux, K. Grolinger, and M. A. M. Capretz, "Transformer-Based Model for Electrical Load Forecasting," *Energies*, vol. 15, no. 14, Art. no. 4993, 2022, doi: 10.3390/en15144993.

- doi: [10.3390/en15144993](https://doi.org/10.3390/en15144993) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Doğal dil işlemedeki Transformer iş akışını yük tahminine uyarlar (N-uzay dönüşümü, bağlamsal öznitelik işleme) ve RNN ile Seq2Seq'e karşı değerlendirir. Okunabilen özette sayısal sonuç kesik. Gelecek çalışmada Transformer alternatifi için kaynak.

**YN03** · K. Ullah *et al.*, "Short-Term Load Forecasting: A Comprehensive Review and Simulation Study With CNN-LSTM Hybrids Approach," *IEEE Access*, vol. 12, pp. 111858–111881, 2024, doi: 10.1109/access.2024.3440631.

- doi: [10.1109/access.2024.3440631](https://doi.org/10.1109/access.2024.3440631) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Kısa vadeli yük tahmini yöntemlerini (zaman serisi, regresyon, YSA, hibrit) kapsamlı biçimde derler ve Pakistan ulusal şebeke verisinde CNN-LSTM hibrit modelini değerlendirir. Okunabilen özette sayısal sonuç kesik. Kısa vadeli yük tahmini literatürünün güncel derlemesi olarak kullanılır.

**YN04** · O. Rubasinghe, X. Zhang, T. K. Chau, Y. H. Chow, T. Fernando, and H. H.-C. Iu, "A Novel Sequence to Sequence Data Modelling Based CNN-LSTM Algorithm for Three Years Ahead Monthly Peak Load Forecasting," *IEEE Transactions on Power Systems*, vol. 39, no. 1, pp. 1932–1947, 2024, doi: 10.1109/tpwrs.2023.3271325.

- doi: [10.1109/tpwrs.2023.3271325](https://doi.org/10.1109/tpwrs.2023.3271325) · durum: duzeltildi · özet kaynağı: OpenAlex özeti
- Üç yıl ilerisinin aylık tepe yükünü tahmin etmek için Seq2Seq yapılı hibrit CNN-LSTM modeli önerir (uzun vadeli tahmin). Okunabilen özette sayısal sonuç kesik. Görevi bizden çok farklıdır (aylık, uzun vade); Seq2Seq'in yük tahmininde kullanımına örnek olarak anılabilir.

**YN05** · J. Moon, S. Rho, and S. W. Baik, "Toward explainable electrical load forecasting of buildings: A comparative study of tree-based ensemble methods with Shapley values," *Sustainable Energy Technologies and Assessments*, vol. 54, Art. no. 102888, 2022, doi: 10.1016/j.seta.2022.102888.

- doi: [10.1016/j.seta.2022.102888](https://doi.org/10.1016/j.seta.2022.102888) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Binaların elektrik yükü tahmininde rastgele orman, GBM, XGBoost, LightGBM ve CatBoost'u karşılaştırır ve sonuçları Shapley değerleriyle açıklar (XELF yöntemi). Okunabilen özette sayısal sonuç kesik. Ağaç modellerinin güçlü bir referans olması ve SHAP kullanımımız (G21) için kaynak.

**YN06** · X. Yao, X. Fu, and C. Zong, "Short-Term Load Forecasting Method Based on Feature Preference Strategy and LightGBM-XGboost," *IEEE Access*, vol. 10, pp. 75257–75268, 2022, doi: 10.1109/access.2022.3192011.

- doi: [10.1109/access.2022.3192011](https://doi.org/10.1109/access.2022.3192011) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- MIC ile kaba, LightGBM ve XGBoost ile ince öznitelik seçimi yapıp iki modelin tahminleriyle hata düzeltmesi yapan bir kısa vadeli yük tahmini yöntemi önerir. Okunabilen özette sayısal sonuç kesik. Ağaç tabanlı yük tahmini örneği (F12 XGBoost).

**YN07** · P. Ma, S. Cui, M. Chen, S. Zhou, and K. Wang, "Review of Family-Level Short-Term Load Forecasting and Its Application in Household Energy Management System," *Energies*, vol. 16, no. 15, Art. no. 5809, 2023, doi: 10.3390/en16155809.

- doi: [10.3390/en16155809](https://doi.org/10.3390/en16155809) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Ev (hane) düzeyi kısa vadeli yük tahmini ve ev enerji yönetim sistemleri literatürünü derler; derin öğrenme yöntemlerini ağ modeli, öznitelik çıkarma ve uyarlanır öğrenme açısından inceler ve olasılıksal tahminle birleştirmenin önemini vurgular. Hane düzeyi tahminin güncel durumu ve gelecek çalışma (olasılıksal tahmin) için kaynak.

**YN08** · F. Petropoulos *et al.*, "Forecasting: theory and practice," *International Journal of Forecasting*, vol. 38, no. 3, pp. 705–871, 2022, doi: 10.1016/j.ijforecast.2021.11.001.

- doi: [10.1016/j.ijforecast.2021.11.001](https://doi.org/10.1016/j.ijforecast.2021.11.001) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Tahmin kuramı ve uygulamasına dair geniş, sistematik olmayan bir derlemedir; tahminlerin hazırlanması, üretilmesi ve değerlendirilmesine ilişkin modelleri, ilkeleri ve gerçek uygulamaları özetler. Değerlendirme ilkeleri (naif referans, ölçek, kronolojik test) için genel başvuru kaynağı.

**YN09** · Z. Zamanzadeh Darban, G. I. Webb, S. Pan, C. Aggarwal, and M. Salehi, "Deep Learning for Time Series Anomaly Detection: A Survey," *ACM Computing Surveys*, vol. 57, no. 1, pp. 1–42, 2025, doi: 10.1145/3691338.

- doi: [10.1145/3691338](https://doi.org/10.1145/3691338) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Zaman serisi anomali tespitinde derin öğrenme yöntemlerini tespit stratejisi (tahmin tabanlı, yeniden yapılandırma tabanlı vb.) ve model türüne göre sınıflandıran güncel bir derlemedir. Tahmin artığı (A3) ve yeniden yapılandırma (A2, LSTM-AE) yaklaşımlarımızın literatürdeki yerini anlatmak için kaynak.

**YN10** · J. Paparrizos, Y. Kang, P. Boniol, R. S. Tsay, T. Palpanas, and M. J. Franklin, "TSB-UAD: an end-to-end benchmark suite for univariate time-series anomaly detection," *Proceedings of the VLDB Endowment*, vol. 15, no. 8, pp. 1697–1711, 2022, doi: 10.14778/3529337.3529354.

- doi: [10.14778/3529337.3529354](https://doi.org/10.14778/3529337.3529354) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Yüzden fazla çalışmayı inceleyerek 13.766 etiketli seriden oluşan TSB-UAD tek değişkenli anomali tespiti kıyas paketini sunar; tek bir veri setinde iyi çıkan yöntemlerin diğerlerinde kötü çıkabildiğini ve bunun 'ilerleme yanılsaması' yarattığını vurgular. Değerlendirme tuzakları bölümü için kaynak.

**YN11** · J. Paparrizos, P. Boniol, T. Palpanas, R. S. Tsay, A. Elmore, and M. J. Franklin, "Volume under the surface: a new accuracy evaluation measure for time-series anomaly detection," *Proceedings of the VLDB Endowment*, vol. 15, no. 11, pp. 2774–2787, 2022, doi: 10.14778/3551793.3551830.

- doi: [10.14778/3551793.3551830](https://doi.org/10.14778/3551793.3551830) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Aralık (olay) şeklindeki anomalilerde nokta tabanlı precision/recall/F1'in eksikliklerini ele alır ve eşikten bağımsız yeni bir doğruluk ölçüsü (VUS) önerir. Okunabilen özette sayısal sonuç kesik. Olay F1 ve PR-AUC'yi birlikte raporlama kararımızın tartışılmasında kaynak.

**YN12** · H. Xu, G. Pang, Y. Wang, and Y. Wang, "Deep Isolation Forest for Anomaly Detection," *IEEE Transactions on Knowledge and Data Engineering*, vol. 35, no. 12, pp. 12591–12604, 2023, doi: 10.1109/tkde.2023.3270293.

- doi: [10.1109/tkde.2023.3270293](https://doi.org/10.1109/tkde.2023.3270293) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Isolation Forest'ın eksen paralel bölmesinin zor anomalileri kaçırması ve yapay bölgelerde yanlı skor üretmesi sorunlarına karşı, rastgele başlatılmış sinir ağlarıyla veriyi rastgele temsillere taşıyıp sonra bölen Deep Isolation Forest'ı önerir. IF referanslarımızın (A1, LEAD IF) sınırlılığını tartışmak için kaynak.

**YN13** · Y. Wei, J. Jang-Jaccard, W. Xu, F. Sabrina, S. Camtepe, and M. Boulic, "LSTM-Autoencoder-Based Anomaly Detection for Indoor Air Quality Time-Series Data," *IEEE Sensors Journal*, vol. 23, no. 4, pp. 3787–3800, 2023, doi: 10.1109/jsen.2022.3230361.

- doi: [10.1109/jsen.2022.3230361](https://doi.org/10.1109/jsen.2022.3230361) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- İç ortam hava kalitesi (CO2) zaman serilerinde LSTM ile otokodlayıcıyı birleştiren ve eşiği yeniden yapılandırma kaybına göre belirleyen bir anomali tespit modeli önerir. Okunabilen özette sayısal sonuç kesik. LSTM-AE (A2) yaklaşımının güncel bir uygulama örneği.

**YN14** · Y. Himeur *et al.*, "AI-big data analytics for building automation and management systems: a survey, actual challenges and future perspectives," *Artificial Intelligence Review*, vol. 56, no. 6, pp. 4929–5021, 2023, doi: 10.1007/s10462-022-10286-2.

- doi: [10.1007/s10462-022-10286-2](https://doi.org/10.1007/s10462-022-10286-2) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Bina otomasyon ve yönetim sistemleri için yapay zekâ ve büyük veri analitiği uygulamalarını (performans değerlendirme, anormal tüketim tespiti, güvenlik vb.) sistematik olarak derler. Bina enerji anomali tespitinin daha geniş bina yönetimi bağlamı için kaynak.

**YN15** · A. Copiaco *et al.*, "An innovative deep anomaly detection of building energy consumption using energy time-series images," *Engineering Applications of Artificial Intelligence*, vol. 119, Art. no. 105775, 2023, doi: 10.1016/j.engappai.2022.105775.

- doi: [10.1016/j.engappai.2022.105775](https://doi.org/10.1016/j.engappai.2022.105775) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Bina enerji tüketiminde zaman serisi görüntüleriyle derin anomali tespiti (yeni aday).

**YN16** · L. Lei, B. Wu, X. Fang, L. Chen, H. Wu, and W. Liu, "A dynamic anomaly detection method of building energy consumption based on data mining technology," *Energy*, vol. 263, Art. no. 125575, 2023, doi: 10.1016/j.energy.2022.125575.

- doi: [10.1016/j.energy.2022.125575](https://doi.org/10.1016/j.energy.2022.125575) · durum: duzeltildi · özet kaynağı: OpenAlex özeti
- Bina enerji izleme platformu verisinde nokta ve toplu anomalileri dinamik olarak tespit eden, denetimsiz kümelemeyi (PSO ile optimize) denetimli algoritmayla birleştiren yarı denetimli bir yöntem önerir. Okunabilen özette sayısal sonuç kesik. Bina enerji anomali tespitinde yarı denetimli yaklaşımlara örnek (LEAD'deki L4-semi ile ilişkili).

**YN17** · Z. Chen, F. Xiao, F. Guo, and J. Yan, "Interpretable machine learning for building energy management: A state-of-the-art review," *Advances in Applied Energy*, vol. 9, Art. no. 100123, 2023, doi: 10.1016/j.adapen.2023.100123.

- doi: [10.1016/j.adapen.2023.100123](https://doi.org/10.1016/j.adapen.2023.100123) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Bina enerji yönetiminde yorumlanabilir makine öğrenmesi çalışmalarını ante-hoc ve post-hoc yaklaşımlar olarak sınıflandırıp eleştirel biçimde karşılaştıran bir derlemedir. SHAP ile öznitelik önemi (G21) ve açıklanabilirlik tartışması için kaynak.

**YN18** · R. Mathumitha, P. Rathika, and K. Manimala, "Intelligent deep learning techniques for energy consumption forecasting in smart buildings: a review," *Artificial Intelligence Review*, vol. 57, no. 2, Art. no. 35, 2024, doi: 10.1007/s10462-023-10660-8.

- doi: [10.1007/s10462-023-10660-8](https://doi.org/10.1007/s10462-023-10660-8) · durum: dogrulandi · özet kaynağı: Crossref özeti
- Akıllı binalarda enerji tüketimi tahmininde kullanılan derin öğrenme yöntemlerini veri seti, yük türü, doğruluk ve metriklere göre derler; yük dalgalanması, hava değişkenliği ve kullanıcı davranışından kaynaklanan zorlukları vurgular. Konut ve konut dışı bina tahmini literatürünün güncel derlemesi.

**YN19** · T. Buaprakhong *et al.*, "An Integrated Framework of Feature Engineering and Machine Learning for Large-Scale Energy Anomaly Detection," *Energy Engineering*, vol. 123, no. 3, pp. 1–10, 2026, doi: 10.32604/ee.2026.069004.

- doi: [10.32604/ee.2026.069004](https://doi.org/10.32604/ee.2026.069004) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- LEAD verisinde zamansal, çevresel ve değer değişimi özniteliklerine ek olarak petrol fiyat endeksleri ile gün doğumu ve batımı gibi dışsal değişkenler ekler; KNN, LightGBM, CatBoost, rastgele orman, sinir ağları gibi çok sayıda modeli karşılaştırır. Abstract'ta sayı yoktur; repodaki 0,952 değeri açık erişimli tam metnin Sonuçlar bölümünde topluluk (ensemble) AUC-ROC olarak geçer (temel öznitelik setiyle 0,948; 2026-11-28'de tam metinde arayarak doğrulandı). Bölme ve nedensellik koşulları tam metinden ayrıca okunmalıdır. LEAD literatür kıyasımızdaki (G23) 'Tech Science' kaynağıdır.

**YN20** · Y. Jiang *et al.*, "Very short-term residential load forecasting based on deep-autoformer," *Applied Energy*, vol. 328, Art. no. 120120, 2022, doi: 10.1016/j.apenergy.2022.120120.

- doi: [10.1016/j.apenergy.2022.120120](https://doi.org/10.1016/j.apenergy.2022.120120) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Konut yükünün çok kısa vadeli tahmini için Autoformer tabanlı model (yeni aday).

**YN21** · V. Pentsos, S. Tragoudas, J. Wibbenmeyer, and N. Khdeer, "A Hybrid LSTM-Transformer Model for Power Load Forecasting," *IEEE Transactions on Smart Grid*, vol. 16, no. 3, pp. 2624–2634, 2025, doi: 10.1109/tsg.2025.3535407.

- doi: [10.1109/tsg.2025.3535407](https://doi.org/10.1109/tsg.2025.3535407) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- LSTM ile Transformer'ı birleştiren optimize edilmiş hibrit bir yük tahmin modeli önerir; ardışık birden çok gelecek zamanın toplam yükünü tahmin edecek şekilde uyarlanır ve konut verisinde mevcut yöntemlerden iyi sonuç bildirir. Gelecek çalışmada hibrit RNN–Transformer alternatifi için kaynak.

**YN22** · N. Mounir, H. Ouadi, and I. Jrhilifa, "Short-term electric load forecasting using an EMD-BI-LSTM approach for smart grid energy management system," *Energy and Buildings*, vol. 288, Art. no. 113022, 2023, doi: 10.1016/j.enbuild.2023.113022.

- doi: [10.1016/j.enbuild.2023.113022](https://doi.org/10.1016/j.enbuild.2023.113022) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: EMD-BiLSTM ile kısa vadeli yük tahmini (yeni aday).

## Projede kullanılan araç ve yöntemlerin temel kaynakları

**TA01** · T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

- doi: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Seyrek veriye duyarlı bir algoritma ve yaklaşık ağaç öğrenimi için ağırlıklı nicel taslak (weighted quantile sketch) içeren ölçeklenebilir ağaç güçlendirme sistemi XGBoost'u tanıtır. Hanede F12 XGBoost referans modelimizin ve ELD'deki karşılığının yöntem kaynağıdır.

**TA02** · G. Ke *et al.*, "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems*, 2017. [Online]. Available: https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html (Erişim: 2026-11-28)

- URL: https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html (erişim 2026-11-28) · durum: url_dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: LightGBM; LEAD final modelimiz (L1) ve L1-FE'nin kullandığı kütüphanenin yöntem kaynağı.

**TA03** · S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems*, 2017. [Online]. Available: https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html (Erişim: 2026-11-28)

- URL: https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html (erişim 2026-11-28) · durum: url_dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: SHAP (Shapley değerleriyle model açıklama); öznitelik önemi analizimizin yöntem kaynağı.

**TA04** · S. M. Lundberg *et al.*, "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, 2020, doi: 10.1038/s42256-019-0138-9.

- doi: [10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9) · durum: dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: Ağaç modelleri için SHAP (TreeSHAP); LEAD SHAP analizinde (LightGBM pred_contrib) kullanılan yöntemin kaynağı.

**TA05** · T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A Next-generation Hyperparameter Optimization Framework," in *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery &amp; Data Mining*, 2019, pp. 2623–2631, doi: 10.1145/3292500.3330701.

- doi: [10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701) · durum: dogrulandi · özet kaynağı: OpenAlex özeti
- Arama uzayını çalışma anında tanımlayan (define-by-run) API, verimli arama ve budama (pruning) stratejileri sunan hiperparametre optimizasyon yazılımı Optuna'yı tanıtır. F10-opt ve F5-opt ile LEAD modellerinin hiperparametre aramasında (TPE + MedianPruner) kullandığımız aracın kaynağıdır.

**TA06** · D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," arXiv:1412.6980, 2014, doi: 10.48550/arXiv.1412.6980.

- doi: [10.48550/arXiv.1412.6980](https://doi.org/10.48550/arXiv.1412.6980) · durum: dogrulandi · özet kaynağı: DataCite açıklaması
- Gradyanın birinci ve ikinci momentlerinin uyarlanır kestirimlerine dayanan, hesaplama açısından verimli ve gürültülü/seyrek gradyanlara uygun stokastik optimizasyon algoritması Adam'ı tanıtır. Bütün sinir ağı modellerimizin eğitiminde kullanılan optimizasyon yöntemidir.

**TA07** · J. Chung, C. Gulcehre, K. Cho, and Y. Bengio, "Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling," arXiv:1412.3555, 2014, doi: 10.48550/arXiv.1412.3555.

- doi: [10.48550/arXiv.1412.3555](https://doi.org/10.48550/arXiv.1412.3555) · durum: dogrulandi · özet kaynağı: DataCite açıklaması
- Tekrarlayan ağlarda LSTM ve GRU gibi kapılı birimleri polifonik müzik ve konuşma modellemede klasik tanh birimleriyle karşılaştırır; kapılı birimlerin daha iyi olduğunu ve GRU'nun LSTM ile benzer başarı verdiğini bulur. LSTM–GRU karşılaştırmamız (F5–F6) için temel kaynak.

**TA08** · P. Malhotra, L. Vig, G. Shroff, and P. Agarwal, "Long short term memory networks for anomaly detection in time series," in *Proc. ESANN*, 2015. [Online]. Available: https://www.esann.org/sites/default/files/proceedings/legacy/es2015-56.pdf (Erişim: 2026-11-28)

- URL: https://www.esann.org/sites/default/files/proceedings/legacy/es2015-56.pdf (erişim 2026-11-28) · durum: url_dogrulandi · özet kaynağı: **yalnız künye** (abstract okunamadı)
- Projedeki yeri: LSTM tahmin hatalarıyla zaman serisi anomali tespiti; tahmin artığı tabanlı dedektörümüzün (A3) öncüllerinden.

**TA09** · P. Malhotra, A. Ramakrishnan, G. Anand, L. Vig, P. Agarwal, and G. Shroff, "LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection," arXiv:1607.00148, 2016, doi: 10.48550/arXiv.1607.00148.

- doi: [10.48550/arXiv.1607.00148](https://doi.org/10.48550/arXiv.1607.00148) · durum: dogrulandi · özet kaynağı: DataCite açıklaması
- Sensör serilerinde normal davranışı yeniden kurmayı öğrenen LSTM tabanlı kodlayıcı–çözücü (EncDec-AD) önerir ve yeniden yapılandırma hatasını anomali skoru olarak kullanır; güç talebi, uzay mekiği, EKG ve motor verilerinde öngörülebilir ve öngörülemez serilerde çalıştığını, 30 ile 500 uzunluğundaki serilerde anomali bulabildiğini gösterir. LSTM-Autoencoder dedektörümüzün (A2) yöntem kaynağıdır.
