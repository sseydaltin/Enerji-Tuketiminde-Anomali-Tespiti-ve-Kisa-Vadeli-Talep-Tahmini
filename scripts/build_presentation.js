/*
 * Final sunumu (docs/sunum/sunum.pptx) üretir.
 *
 * Kullanım:
 *   python scripts/export_presentation_numbers.py          # sayılar: docs/sunum/sunum_sayilar.json
 *   NODE_PATH=<pptxgenjs kurulu node_modules> node scripts/build_presentation.js
 *
 * Girdi : docs/sunum/sunum_sayilar.json (rapordaki sayılar, kaynaklarıyla), docs/rapor/figures/*.png,
 *         docs/sunum/figures/*.png (sade sürümler: python scripts/build_presentation_figures.py),
 *         docs/sunum/yedek/*.png (demo yedek ekran görüntüleri)
 * Çıktı : docs/sunum/sunum.pptx
 *
 * Kurallar: slaytta elle sayı yazılmaz; her sayı N("ad") ile rapordaki kaynaktan gelir. Slayt başına en çok
 * 3–4 madde ve tek ana görsel. Tek yazı tipi (Calibri); renkler rapordaki görsellerle aynı (Okabe–Ito rolleri).
 * pptxgenjs projenin bağımlılığı değildir (yalnız bu belgeyi üretmek için, repo dışında kurulur).
 */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const JSZip = require("jszip");

const ROOT = path.resolve(__dirname, "..");
const FIG = path.join(ROOT, "docs", "rapor", "figures");
const SFIG = path.join(ROOT, "docs", "sunum", "figures");   // sunuma özel sade görseller (build_presentation_figures.py)
const YEDEK = path.join(ROOT, "docs", "sunum", "yedek");
const OUT = path.join(ROOT, "docs", "sunum", "sunum.pptx");
const NUMS = JSON.parse(fs.readFileSync(path.join(ROOT, "docs", "sunum", "sunum_sayilar.json"), "utf8"));

/** Rapordaki sayı (Türkçe biçimli). Bilinmeyen ad hata verir: sunumda kaynaksız sayı olamaz. */
function N(name) {
  if (!(name in NUMS)) throw new Error(`Sayı bulunamadı: ${name}`);
  return NUMS[name].tr;
}

// Renkler: rapordaki görsellerin rol paleti (build_report_assets.py)
const COL = {
  final: "0072B2", nn: "009E73", classic: "CC79A7", naive: "80868C",
  gap: "E69F00", frozen: "56B4E9", other: "D55E00",
  ink: "222222", muted: "5F6368", light: "EEF4F9", white: "FFFFFF",
};
const FONT = "Calibri";
const W = 13.333, H = 7.5, MX = 0.6;            // LAYOUT_WIDE, yatay kenar boşluğu

/** PNG piksel boyutu (en-boy oranını korumak için). */
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

/** Görseli verilen kutuya en-boy oranını koruyarak sığdırır ve kutuda ortalar. */
function fitImage(slide, file, box, name) {
  const { w, h } = pngSize(file);
  let iw = box.w, ih = box.w * h / w;
  if (ih > box.h) { ih = box.h; iw = box.h * w / h; }
  slide.addImage({ path: file, x: box.x + (box.w - iw) / 2, y: box.y + (box.h - ih) / 2, w: iw, h: ih,
                   altText: name, objectName: name });
  return { x: box.x + (box.w - iw) / 2, y: box.y + (box.h - ih) / 2, w: iw, h: ih };
}

/** Madde listesi (en çok 4 madde). items: metin ya da [{text, options}] dizisi. */
function bullets(slide, items, box, size = 16) {
  const runs = [];
  items.forEach((it, i) => {
    const parts = Array.isArray(it) ? it : [{ text: it }];
    parts.forEach((p, j) => {
      const last = j === parts.length - 1;
      runs.push({ text: p.text, options: { ...(p.options || {}), bullet: j === 0 ? { indent: 18 } : undefined,
        breakLine: last && i < items.length - 1, paraSpaceAfter: 10 } });
    });
  });
  slide.addText(runs, { x: box.x, y: box.y, w: box.w, h: box.h, fontFace: FONT, fontSize: size, color: COL.ink,
                        valign: "top", margin: 4, isTextBox: true, objectName: "maddeler" });
}

/** Büyük sayı kartı: değer + kısa açıklama. */
function stat(slide, x, y, w, value, label, color = COL.final, h = 1.35) {
  slide.addShape("roundRect", { x, y, w, h, fill: { color: COL.light }, line: { color: COL.light }, rectRadius: 0.08,
                                objectName: "kart" });
  slide.addText(value, { x: x + 0.15, y: y + 0.08, w: w - 0.3, h: 0.7, fontFace: FONT, fontSize: 30, bold: true,
                         color, margin: 0, isTextBox: true, objectName: "kart_deger" });
  slide.addText(label, { x: x + 0.15, y: y + 0.78, w: w - 0.3, h: h - 0.85, fontFace: FONT, fontSize: 13,
                         color: COL.muted, valign: "top", margin: 0, isTextBox: true, objectName: "kart_aciklama" });
}

/** Konuşmacı notu: anlatım + kimin anlatacağı. */
function notes(slide, who, text) {
  slide.addNotes(`Anlatan: ${who}\n\n${text}`);
}

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.author = "Dilara YILDIRIM, Şeyda ALTIN";
  pres.title = "Enerji Tüketiminde Anomali Tespiti ve Kısa Vadeli Talep Tahmini";
  pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

  // Sayfa düzenleri: kapak/kapanış (koyu), içerik (başlık + slayt numarası)
  pres.defineSlideMaster({
    title: "KAPAK", background: { color: COL.final },
    objects: [{ placeholder: { options: { name: "title", type: "title", x: MX, y: 2.2, w: W - 2 * MX, h: 1.6,
      fontFace: FONT, fontSize: 40, bold: true, color: COL.white, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 4.0, w: W - 2 * MX, h: 2.0,
      fontFace: FONT, fontSize: 18, color: COL.white, valign: "top", align: "left" }, text: "" } }],
  });
  pres.defineSlideMaster({
    title: "ICERIK", background: { color: COL.white },
    objects: [{ placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX, h: 0.85,
      fontFace: FONT, fontSize: 30, bold: true, color: COL.ink, valign: "middle", align: "left", margin: 0 }, text: "" } }],
    slideNumber: { x: W - 1.0, y: H - 0.5, w: 0.5, h: 0.3, fontFace: FONT, fontSize: 11, color: COL.muted, align: "right" },
  });

  const TOP = 1.4, BOTTOM = H - 0.6;             // içerik alanı
  const content = (section, title) => {
    const s = pres.addSlide({ masterName: "ICERIK", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    return s;
  };

  // 1 — Kapak
  pres.addSection({ title: "Giriş" });
  let s = pres.addSlide({ masterName: "KAPAK", sectionTitle: "Giriş" });
  s.addText("Enerji Tüketiminde Anomali Tespiti ve Kısa Vadeli Talep Tahmini", { placeholder: "title" });
  s.addText([
    { text: "Dilara YILDIRIM · Şeyda ALTIN", options: { bold: true, breakLine: true } },
    { text: "YMÜ425 – Uygulamalı Sinir Ağları · Fırat Üniversitesi · 2026–2027 Güz" },
  ], { placeholder: "body" });
  notes(s, "Dilara", "Merhaba, projemiz elektrik tüketiminde iki soruyu birlikte ele alıyor: gelecek gün ne kadar tüketim olacağı ve gözlenen tüketimin ne zaman olağandışı olduğu. Önce problemi ve veri setlerini, sonra sinir ağı mimarilerini ve deneyleri anlatacağız. Ardından canlı demoyu gösterip sonuçları yorumlayacağız.");

  // 2 — Problem ve amaç
  s = content("Giriş", "Problem ve amaç: iki soru, tek veri hattı");
  const cardW = 4.4;
  [["1", "Ne kadar tüketilecek?", `Geçmiş ${N("lookback_f10_opt")} saatten gelecek ${N("horizon")} saatin saatlik tüketimi`, COL.final],
   ["2", "Ne olağandışı?", "Gözlenen tüketimin tahminden ya da olağan davranıştan anlamlı sapması", COL.other]]
    .forEach(([num, head, body, color], i) => {
      const y = TOP + 0.1 + i * 1.75;
      s.addShape("ellipse", { x: MX, y: y + 0.1, w: 0.7, h: 0.7, fill: { color }, line: { color }, objectName: "soru_no" });
      s.addText(num, { x: MX, y: y + 0.1, w: 0.7, h: 0.7, fontFace: FONT, fontSize: 24, bold: true, color: COL.white,
                       align: "center", valign: "middle", margin: 0, isTextBox: true });
      s.addText(head, { x: MX + 0.9, y, w: cardW - 0.9, h: 0.5, fontFace: FONT, fontSize: 22, bold: true, color: COL.ink,
                        margin: 0, isTextBox: true });
      s.addText(body, { x: MX + 0.9, y: y + 0.5, w: cardW - 0.9, h: 0.9, fontFace: FONT, fontSize: 16, color: COL.muted,
                        valign: "top", margin: 0, isTextBox: true });
    });
  bullets(s, ["Bağ: iyi bir tahmin modelinin artığı (gözlem − tahmin) anomali skoru olur"],
          { x: MX, y: TOP + 3.7, w: cardW, h: 1.2 });
  fitImage(s, path.join(SFIG, "S01_sistem_akisi.png"), { x: 5.2, y: TOP - 0.1, w: W - 5.2 - MX + 0.2, h: BOTTOM - TOP + 0.2 }, "Sistem akışı");
  notes(s, "Dilara", "Birinci soru talep tahmini: geçmiş tüketimden ertesi günün saatlik tüketimini tahmin ediyoruz. İkinci soru anomali tespiti: tüketimin olağan davranıştan ne zaman saptığını buluyoruz. İki soruyu birbirine bağlayan fikir şu: iyi bir tahmin modelinin hatası, yani gözlem ile tahmin arasındaki fark, anomali skoru olarak kullanılabilir. Sağdaki şema üç veri seti için ortak hattı gösteriyor.");

  // 3 — Veri setleri: hane ve şebeke
  pres.addSection({ title: "Veri setleri" });
  s = content("Veri setleri", "Veri setleri: hane ve şebeke");
  bullets(s, [
    [{ text: "Hane (UCI IHEPC): ", options: { bold: true } }, { text: `tek ev, dakikalık ölçüm saatliğe indirgendi; ${N("hane_saat")} saat` }],
    [{ text: "Şebeke (UCI ELD): ", options: { bold: true } }, { text: `${N("eld_musteri_secilen")} müşterinin toplam yükü; ${N("eld_saat")} saat` }],
    "Şebekede hane yöntemleri ayarları değiştirilmeden uygulandı",
    "Hanede gerçek anomali etiketi yok: anomaliler verinin kopyasına kontrollü olarak eklendi",
  ], { x: MX, y: TOP + 0.1, w: 5.0, h: BOTTOM - TOP });
  fitImage(s, path.join(FIG, "G08_ornek_seriler.png"), { x: 5.9, y: TOP, w: W - 5.9 - MX, h: BOTTOM - TOP }, "Örnek seriler");
  notes(s, "Dilara", `Ana veri, Fransa'da tek bir hanenin Aralık 2006 – Kasım 2010 arasındaki dakikalık ölçümleri; bunları saatliğe indirdik ve ${N("hane_saat")} saatlik bir seri elde ettik. Aynı yöntemleri Portekiz'deki ${N("eld_musteri_secilen")} müşterinin toplam yüküne de uyguladık, böylece toplulaştırmanın etkisini görebildik. Grafikte hane serisinin şebekeye göre ne kadar düzensiz olduğu görülüyor. Hanede gerçek anomali etiketi olmadığı için anomalileri verinin bir kopyasına biz ekledik.`);

  // 4 — LEAD
  s = content("Veri setleri", "LEAD1.0: gerçek etiketli bina verisi");
  const lead = fitImage(s, path.join(FIG, "G17_lead_alt_tur_ornekleri.png"), { x: MX, y: TOP, w: W - 2 * MX, h: 3.4 }, "LEAD alt tür örnekleri");
  bullets(s, [
    `${N("lead_bina")} ticari bina, bir yıl, elle etiketlenmiş anomaliler (anomali oranı %${N("lead_anomali_yuzde")})`,
    "Neden eklendi: yöntemleri gerçek etiketlerle sınamak (ek doğrulama)",
    `Etiketlerin çoğu veri kalitesi olayı: donmuş okuma %${N("lead_pay_frozen")}, boşluk kenarı %${N("lead_pay_gap_edge")}, davranışsal %${N("lead_pay_other")}`,
    `Bina bazında bölme: ${N("lead_train_bina")} / ${N("lead_val_bina")} / ${N("lead_test_bina")} bina, ${N("lead_seed_n")} seed`,
  ], { x: MX, y: lead.y + lead.h + 0.25, w: W - 2 * MX, h: BOTTOM - (lead.y + lead.h + 0.25) });
  notes(s, "Dilara", "Hanede gerçek etiket olmadığı için LEAD1.0 veri setini ek doğrulama olarak ekledik. Bu veride ticari binaların sayaç okumaları elle anomali olarak etiketlenmiş. İncelediğimizde etiketlerin çoğunun donmuş okuma ve veri boşluğu gibi veri kalitesi olayları olduğunu gördük; bu yüzden asıl ilgilendiğimiz davranışsal anomalileri ayrı bir alt tür olarak değerlendirdik. Görülmemiş binalara genellemeyi ölçmek için bölmeyi bina bazında yaptık.");

  // 5 — Veri hazırlama, sızıntı önlemleri ve test protokolü
  s = content("Veri setleri", "Veri hazırlama, sızıntı önlemleri ve test protokolü");
  const split = fitImage(s, path.join(FIG, "G09_bolme_zaman_cizelgesi.png"), { x: MX, y: TOP, w: W - 2 * MX, h: 3.3 }, "Bölme çizelgesi");
  bullets(s, [
    "Kronolojik bölme: eğitim → val-dev (seçimler) → val-hold → test; test her veri setinde bir kez",
    "Ölçekleyici ve modeller yalnız eğitimde; hedef penceresi küme sınırını aşmaz",
    "Anomaliler ham verinin kopyasına eklendi; LEAD'de yalnız geçmişe bakan öznitelik",
    `Seçim kuralı: seed başına eşleştirilmiş fark; gürültü düzeyindeyse en basit model`,
  ], { x: MX, y: split.y + split.h + 0.25, w: W - 2 * MX, h: BOTTOM - (split.y + split.h + 0.25) });
  notes(s, "Dilara", "Veriyi hiçbir zaman rastgele bölmedik; zaman sırasına göre eğitim, iki parçalı doğrulama ve test kümeleri oluşturduk. Bütün seçimler doğrulamanın ilk yarısında yapıldı ve test kümesi her veri setinde yalnız bir kez, her şey sabitlendikten sonra kullanıldı. Ölçekleyiciler ve modeller yalnız eğitim verisiyle uyduruldu; anomaliler de verinin ayrı bir kopyasına eklendi. Modeller arasındaki farkları aynı seed'lerdeki eşleştirilmiş farklarla değerlendirdik.");

  // 6 — Seq2Seq-LSTM
  pres.addSection({ title: "Yöntem" });
  s = content("Yöntem", `Seq2Seq-LSTM: ${N("lookback_f10_opt")} saat geçmiş → ${N("horizon")} saat tahmin`);
  const seq = fitImage(s, path.join(FIG, "G02_mimari_seq2seq.png"), { x: MX, y: TOP + 0.1, w: W - 2 * MX, h: 2.9 }, "Seq2Seq-LSTM mimarisi");
  const cy = seq.y + seq.h + 0.35, cw = (W - 2 * MX - 0.6) / 3;
  [["Kodlayıcı", `Geçmiş [B, ${N("lookback_f10_opt")}, ${N("nfeat_f10_opt")}] → son durum (h, c), her biri [${N("layers_f10_opt")}, B, ${N("hidden_f10_opt")}]`],
   ["Çözücü", `Yalnız hedef saatlerin takvimi [B, ${N("horizon")}, ${N("n_takvim")}]; önceki tahmin verilmez (teacher forcing yok)`],
   ["Çıktı", `[B, ${N("horizon")}] kW · ${N("param_f10_opt")} parametre · final: ${N("w_s2s")}·Seq2Seq + ${N("w_lstm")}·LSTM`]]
    .forEach(([head, body], i) => {
      const x = MX + i * (cw + 0.3);
      s.addShape("roundRect", { x, y: cy, w: cw, h: 2.0, fill: { color: COL.light }, line: { color: COL.light }, rectRadius: 0.08 });
      s.addText(head, { x: x + 0.2, y: cy + 0.15, w: cw - 0.4, h: 0.45, fontFace: FONT, fontSize: 18, bold: true,
                        color: COL.final, margin: 0, isTextBox: true });
      s.addText(body, { x: x + 0.2, y: cy + 0.65, w: cw - 0.4, h: 1.25, fontFace: FONT, fontSize: 15, color: COL.ink,
                        valign: "top", margin: 0, isTextBox: true });
    });
  notes(s, "Şeyda", `Final tahmin modelimizin çekirdeği bu kodlayıcı–çözücü LSTM. Kodlayıcı son ${N("lookback_f10_opt")} saatin tüketimini ve takvim bilgisini okuyup bir durum vektörüne sıkıştırıyor. Çözücü bu durumdan başlıyor ve her hedef saat için yalnızca o saatin önceden bilinen takvimini alıyor; kendi önceki tahminini almadığı için hata adım adım birikmiyor. Final model bu ağın ${N("w_s2s")} ve düz LSTM'in ${N("w_lstm")} ağırlıklı ortalaması.`);

  // 7 — LSTM, GRU, LSTM-Autoencoder
  s = content("Yöntem", "LSTM, GRU ve LSTM-Autoencoder");
  const gru = fitImage(s, path.join(SFIG, "S04_gru.png"), { x: MX, y: TOP - 0.1, w: W - 2 * MX, h: 4.0 }, "GRU mimarileri");
  const by = gru.y + gru.h + 0.2, bw = (W - 2 * MX - 0.4) / 2;
  bullets(s, [
    [{ text: "LSTM: ", options: { bold: true } }, { text: `[B, ${N("lookback_f5_opt")}, ${N("nfeat_f5_opt")}] → ${N("layers_f5_opt")} × ${N("hidden_f5_opt")} → son gizli durum → [B, ${N("horizon")}]` }],
    [{ text: "GRU (hane): ", options: { bold: true } }, { text: `[B, ${N("lookback_f6_c")}, ${N("nfeat_f6_c")}]; aynı çıktı başlığı, daha az kapı` }],
  ], { x: MX, y: by, w: bw, h: BOTTOM - by }, 15);
  bullets(s, [
    [{ text: "GRU (LEAD): ", options: { bold: true } }, { text: `son ${N("lead_window")} saat → t saatinin anomali olasılığı; ağırlıklı BCE` }],
    [{ text: "LSTM-Autoencoder: ", options: { bold: true } }, { text: `[B, ${N("ae_window")}, 1] → ${N("ae_hidden")} → ${N("ae_latent")} darboğaz → yeniden yapılandırma hatası` }],
  ], { x: MX + bw + 0.4, y: by, w: bw, h: BOTTOM - by }, 15);
  notes(s, "Şeyda", `Düz LSTM aynı geçmişi okuyup son gizli durumdan ${N("horizon")} saati tek seferde üretiyor. GRU'yu LSTM ile aynı çıktı başlığıyla kurduk; daha az kapısı olduğu için daha az parametre içeriyor. LEAD'de GRU'yu bir sınıflandırıcı olarak kullandık: son ${N("lead_window")} saate bakıp o saatin anomali olasılığını veriyor. LSTM-Autoencoder ise ${N("ae_window")} saatlik pencereyi dar bir boğazdan geçirip geri kuruyor; iyi kurulamayan pencereler anomali sayılıyor.`);

  // 8 — Hane tahmini
  pres.addSection({ title: "Sonuçlar" });
  s = content("Sonuçlar", "Hane: 24 saatlik tahmin (test)");
  stat(s, MX, TOP + 0.1, 4.6, `${N("fc_f13_test_mae")} kW`, `F13-ens test MAE (± ${N("fc_f13_test_mae_std")}, seed ortalaması); bütün modeller arasında en düşük`);
  stat(s, MX, TOP + 1.65, 4.6, `%${N("fc_f13_test_sn")}`, "Haftalık mevsimsel naife (SN168) göre hata azalması; doğrulamadaki kazanç korundu", COL.nn);
  bullets(s, [`RMSE ve R²'de XGBoost önde: RMSE ${N("fc_f12_test_rmse")} kW (F13-ens ${N("fc_f13_test_rmse")} kW); "en iyi model" metriğe bağlı`],
          { x: MX, y: TOP + 3.3, w: 4.6, h: 1.6 });
  fitImage(s, path.join(FIG, "G12_tahmin_model_karsilastirma.png"), { x: 5.5, y: TOP, w: W - 5.5 - MX, h: BOTTOM - TOP }, "Tahmin modelleri karşılaştırması");
  notes(s, "Dilara", `Final topluluk modeli testte ${N("fc_f13_test_mae")} kilovat ortalama mutlak hata verdi ve haftalık naif yönteme göre hatayı yüzde ${N("fc_f13_test_sn")} azalttı. Bütün sinir ağları ve XGBoost naif yöntemlerden ve Ridge'den daha iyi. Ancak RMSE ve R²'de XGBoost önde; bunun olası nedeni Seq2Seq'in tepe değerleri küçük tahmin etmesi. Bu yüzden "en iyi model" iddiası kullanılan metriğe bağlı.`);

  // 9 — Hane anomali
  s = content("Sonuçlar", "Hane: anomali tespiti (A3-s2s-norm)");
  const an = fitImage(s, path.join(FIG, "G15_hane_anomali_donemler.png"), { x: MX, y: TOP, w: W - 2 * MX, h: 3.4 }, "Anomali olay F1");
  const sy = an.y + an.h + 0.25, sw = (W - 2 * MX - 0.6) / 3;
  stat(s, MX, sy, sw, `${N("an_val_dev_main_a3_s2s_norm_f1")} → ${N("an_test_main_a3_s2s_norm_f1")}`, "Olay F1: val-dev → test", COL.final);
  stat(s, MX + sw + 0.3, sy, sw, `${N("hedef_h3_f1")}`, "Olay F1 hedefi: karşılanmadı; testte z-skoru ile ayırt edilemedi", COL.other);
  stat(s, MX + 2 * (sw + 0.3), sy, sw, `${N("an_test_main_a3_s2s_norm_prauc")} / ${N("an_test_main_a0_prauc")}`, "Test PR-AUC: A3 / z-skoru (sıralama gücü korunuyor)", COL.nn);
  notes(s, "Dilara", `Anomali için final yöntem, Seq2Seq'in bir saat ilerideki tahmin hatasını o saatin olağan hata düzeyine bölüyor. Olay F1 değeri doğrulamada ${N("an_val_dev_main_a3_s2s_norm_f1")} iken testte ${N("an_test_main_a3_s2s_norm_f1")}'e düştü; ${N("hedef_h3_f1")} hedefini karşılayamadık ve bunu açıkça raporluyoruz. Testte basit z-skorundan ayırt edilemedi, ama eşikten bağımsız PR-AUC'de daha iyi; yani sorun sıralamada değil eşikte.`);

  // 10 — Hane ve şebeke
  s = content("Sonuçlar", "Aynı yöntemler, iki toplulaştırma düzeyi");
  const hs = fitImage(s, path.join(FIG, "G16_hane_vs_sebeke.png"), { x: MX, y: TOP, w: W - 2 * MX, h: 3.4 }, "Hane ve şebeke");
  const hy = hs.y + hs.h + 0.25;
  stat(s, MX, hy, sw, `%${N("hs_b_24h_f13_hane_mape")} → %${N("hs_b_24h_f13_sebeke_mape")}`, "F13-ens MAPE*: hane → şebeke", COL.final);
  stat(s, MX + sw + 0.3, hy, sw, `${N("hsa_a3_s2s_norm_hane_f1")} → ${N("hsa_a3_s2s_norm_sebeke_f1")}`, "Anomali olay F1: hane → şebeke", COL.nn);
  stat(s, MX + 2 * (sw + 0.3), hy, sw, `%${N("hs_b_24h_f12_sebeke_sn")} / %${N("hs_b_24h_f13_sebeke_sn")}`, "Şebekede SN168'e göre kazanç: XGBoost / F13-ens (ayarlar hanede seçildi)", COL.classic);
  notes(s, "Dilara", `Aynı yöntemleri hiç ayar değiştirmeden şebeke yüküne uyguladık. Tahmin hatası yüzde ${N("hs_b_24h_f13_hane_mape")}'dan yüzde ${N("hs_b_24h_f13_sebeke_mape")}'e indi, anomali olay F1 değeri ${N("hsa_a3_s2s_norm_sebeke_f1")}'e çıktı. Şebekede XGBoost önde, ama derin modellerin ayarları hanede seçildiği için oradaki sonuçlar bir alt sınır.`);

  // 11 — LEAD val → test
  s = content("Sonuçlar", "LEAD: doğrulamadan teste");
  bullets(s, [
    `Final: LightGBM (L1 behavior); test ROC-AUC ${N("ld_test_l1_behavior_genel_roc_auc")}, genel PR-AUC ${N("ld_test_l1_behavior_genel_pr_auc")}`,
    `Davranışsal anomali PR-AUC ${N("ld_test_l1_behavior_other_pr_auc")} (rastgele skor ≈ ${N("ld_test_l1_behavior_other_taban")})`,
    "Bütün modellerde val → test artışı: test parçalarında kolay yakalanan donmuş okuma payı daha yüksek",
    `Kaggle birincisi ${N("lit_kaggle_roc")}: gizli binalar ve geleceğe bakan öznitelik; doğrudan kıyaslanmaz`,
  ], { x: MX, y: TOP + 0.1, w: 4.4, h: BOTTOM - TOP });
  fitImage(s, path.join(SFIG, "S18_lead_val_test.png"), { x: 5.2, y: TOP - 0.1, w: W - 5.2 - MX + 0.2, h: BOTTOM - TOP + 0.2 }, "LEAD val ve test");
  notes(s, "Şeyda", `LEAD'de final model LightGBM oldu ve testte ${N("ld_test_l1_behavior_genel_roc_auc")} ROC-AUC verdi. Davranışsal anomalilerde PR-AUC ${N("ld_test_l1_behavior_other_pr_auc")}; bu, rastgele skorun yaklaşık ${N("l1_other_kat")} katı ama mutlak olarak düşük. Doğrulamadan teste kurallar dahil bütün modellerin skoru arttı; bunun olası nedeni test parçalarında kolay yakalanan donmuş okumaların daha fazla olması. Kaggle'daki ${N("lit_kaggle_roc")} değeri farklı koşullarda elde edildiği için doğrudan kıyaslamıyoruz.`);

  // 12 — Canlı demo
  pres.addSection({ title: "Demo" });
  s = content("Demo", "Canlı demo");
  const dw = (W - 2 * MX - 0.6) / 3;
  [["a", "Talep Tahmini", "Bir test gününde modelin 24 saatlik tahmini, gerçek tüketim ve basit yöntem (SN168)", COL.final],
   ["b", "Anomali Tespiti", "Seriye yapay anomali eklenir; skorun eşiği geçip alarm verdiği görülür", COL.other],
   ["c", "Gerçek Etiketli Veri", "LEAD binasında gerçek etiketler ve final modelin alarmları", COL.nn]]
    .forEach(([k, head, body, color], i) => {
      const x = MX + i * (dw + 0.3), y = TOP + 0.4;
      s.addShape("roundRect", { x, y, w: dw, h: 3.6, fill: { color: COL.light }, line: { color: COL.light }, rectRadius: 0.1 });
      s.addShape("ellipse", { x: x + 0.3, y: y + 0.3, w: 0.8, h: 0.8, fill: { color }, line: { color } });
      s.addText(k, { x: x + 0.3, y: y + 0.3, w: 0.8, h: 0.8, fontFace: FONT, fontSize: 26, bold: true, color: COL.white,
                     align: "center", valign: "middle", margin: 0, isTextBox: true });
      s.addText(head, { x: x + 0.3, y: y + 1.3, w: dw - 0.6, h: 0.6, fontFace: FONT, fontSize: 22, bold: true,
                        color: COL.ink, margin: 0, isTextBox: true });
      s.addText(body, { x: x + 0.3, y: y + 2.0, w: dw - 0.6, h: 1.4, fontFace: FONT, fontSize: 16, color: COL.muted,
                        valign: "top", margin: 0, isTextBox: true });
    });
  s.addText("Tarayıcıya geçiş: python -m streamlit run app/streamlit_app.py · Demo çökerse: gizli yedek slaytlar",
            { x: MX, y: TOP + 4.4, w: W - 2 * MX, h: 0.5, fontFace: FONT, fontSize: 14, color: COL.muted, margin: 0,
              isTextBox: true, objectName: "demo_notu" });
  notes(s, "Şeyda", "Şimdi tarayıcıya geçip uygulamayı canlı gösteriyoruz. Önce talep tahmini sayfasında bir test günü için modelin tahminini, gerçek tüketimi ve basit yöntemi karşılaştırıyoruz. Sonra anomali sayfasında seriye yapay bir anomali ekleyip modelin bunu yakaladığını gösteriyoruz. Son olarak LEAD sayfasında gerçek etiketleri ve modelin alarmlarını gösteriyoruz; uygulama açılmazsa sunumun sonundaki gizli yedek slaytlarla devam ediyoruz.");

  // 13 — Yorum: skorlar neden bu düzeyde
  pres.addSection({ title: "Yorum" });
  s = content("Yorum", "Yorum: skorlar neden bu düzeyde?");
  const yr = fitImage(s, path.join(FIG, "G19_lead_alt_tur_prauc.png"), { x: MX, y: TOP, w: W - 2 * MX, h: 3.3 }, "LEAD alt tür PR-AUC");
  bullets(s, [
    `Hane: eşik ve ölçek kışta seçildi, test yazda; gündüz tüketimi ${N("donem_val_dev_gunduz")} → ${N("donem_test_gunduz")} kW, desen duyarlılığı ${N("at_val_dev_a3_s2s_norm_pattern")} → ${N("at_test_a3_s2s_norm_pattern")}`,
    "Şebeke: toplulaştırma tek tek müşterilerin dalgalanmalarını götürüyor (olası açıklama)",
    `LEAD: genel skor veri kalitesi olaylarından geliyor (donmuş okuma PR-AUC ${N("ld_test_l1_behavior_frozen_pr_auc")}); davranışsal anomaliler zor`,
  ], { x: MX, y: yr.y + yr.h + 0.25, w: W - 2 * MX, h: BOTTOM - (yr.y + yr.h + 0.25) });
  notes(s, "Ortak (Dilara: hane ve şebeke; Şeyda: LEAD)", "Hanede düşüşün iki kaynağı var: eşik ve normalizasyon kış ağırlıklı doğrulamada seçildi, test ise yaz döneminde; ayrıca yazın gündüz tüketimi düşük olduğu için eklenen desen anomalileri de küçüldü. Şebekede sonuçların çok daha iyi olmasının olası açıklaması, toplulaştırmanın bireysel dalgalanmaları götürmesi. LEAD'de genel skorun yüksek olmasının nedeni, etiketlerin çoğunun kolay yakalanan donmuş okumalar olması; davranışsal anomalilerde bütün modeller zorlanıyor.");

  // 14 — Yorum: LEAD finali, GRU, test sonrası gözlem, sınırlılıklar
  s = content("Yorum", "Yorum: LEAD finali, GRU ve sınırlılıklar");
  const yr2 = fitImage(s, path.join(FIG, "G22_sinir_agi_vs_diger.png"), { x: MX, y: TOP, w: W - 2 * MX, h: 3.2 }, "Sinir ağı ve diğer modeller");
  bullets(s, [
    `Final neden LightGBM: GRU modelleri en iyi modele göre gürültü sınırını aştı; LightGBM+GRU topluluğunda GRU ağırlığı ${N("lead_seed_n")} seed'in ${N("lead_l5_seed_w1")} tanesinde 0`,
    `GRU (L2-FE) test genel PR-AUC ${N("ld_test_l2_fe_full_genel_pr_auc")}, aynı öznitelikli LightGBM ${N("ld_test_l1_fe_full_genel_pr_auc")}`,
    `Test sonrası gözlem: L1-FE davranışsal PR-AUC ${N("ld_test_l1_fe_full_other_pr_auc")}, final ${N("ld_test_l1_behavior_other_pr_auc")}; final değiştirilmedi`,
    `Sınırlılıklar: tek hane, sentetik etiket, test mevsimi, seed başına ${N("lead_val_bina")} doğrulama binası`,
  ], { x: MX, y: yr2.y + yr2.h + 0.2, w: W - 2 * MX, h: BOTTOM - (yr2.y + yr2.h + 0.2) }, 15);
  notes(s, "Ortak (Şeyda: LEAD; Dilara: sınırlılıklar)", `Seçim kuralımız sinir ağına, ağaç modeliyle istatistiksel olarak eşdeğer olduğu durumda öncelik veriyordu; ama GRU modelleri en iyi modele göre gürültü sınırını aştı ve topluluklarda GRU'nun ağırlığı çoğu seed'de sıfır çıktı. Testte GRU ${N("ld_test_l2_fe_full_genel_pr_auc")}, aynı öznitelikli LightGBM ${N("ld_test_l1_fe_full_genel_pr_auc")} genel PR-AUC verdi. Test sonucunu gördükten sonra öznitelik mühendisliği yapılmış LightGBM'in daha iyi genelleştiğini gözlemledik; ama protokol gereği final modeli değiştirmedik. Başlıca sınırlılıklar tek hane, sentetik etiketler ve doğrulama kümesinin küçüklüğü.`);

  // 15 — Sonuç ve gelecek çalışmalar
  pres.addSection({ title: "Sonuç" });
  s = content("Sonuç", "Sonuç ve gelecek çalışmalar");
  [["H1", "Sızıntısız veri hattı", "Karşılandı", COL.nn],
   ["H2", `RMSE, SN168'den %${N("h2_rmse_kazanc")} düşük (hedef %${N("hedef_h2_rmse")})`, "Karşılandı", COL.nn],
   ["H3", `Olay F1 ${N("an_test_main_a3_s2s_norm_f1")} (hedef ${N("hedef_h3_f1")})`, "Karşılanmadı", COL.other],
   ["H4", "Hata analizi ve demo; A3–v2 kural doğrulaması yapılmadı", "Kısmen", COL.gap]].forEach(([code, body, state, color], i) => {
    const y = TOP + 0.1 + i * 1.2;
    s.addShape("roundRect", { x: MX, y, w: 5.6, h: 1.0, fill: { color: COL.light }, line: { color: COL.light }, rectRadius: 0.08 });
    s.addText(code, { x: MX + 0.2, y, w: 0.8, h: 1.0, fontFace: FONT, fontSize: 22, bold: true, color, valign: "middle",
                      margin: 0, isTextBox: true });
    s.addText([{ text: state, options: { bold: true, color, breakLine: true } }, { text: body, options: { color: COL.ink } }],
              { x: MX + 1.0, y, w: 4.5, h: 1.0, fontFace: FONT, fontSize: 15, valign: "middle", margin: 0, isTextBox: true });
  });
  bullets(s, [
    "Toplulaştırma düzeyi, başarıyı yöntem seçiminden daha çok belirliyor",
    "Kışta seçilen eşik ve yıllık normalizasyon yaza taşınmıyor",
    "Gelecek: mevsime duyarlı eşik, kayan başlangıçlı değerlendirme, LEAD'de bina gruplu çapraz doğrulamayla seçim",
  ], { x: 6.8, y: TOP + 0.1, w: W - 6.8 - MX, h: BOTTOM - TOP }, 18);
  notes(s, "Ortak (Dilara: hedefler; Şeyda: gelecek çalışmalar)", "H1 ve H2 hedeflerini karşıladık. H4'ü kısmen karşıladık: hata analizi ve demo hazır, ancak v2 ana koda birleştirilmediği için A3 ile v2 karşılaştırmasının uygulamada ve deney betiğinde aynı kuralı kullandığını doğrulamadık. Anomali tespitindeki olay F1 hedefini (H3) karşılayamadık ve bunun nedenlerini gösterdik. En önemli dersimiz, toplulaştırma düzeyinin başarıyı yöntem seçiminden daha fazla belirlemesi. İkinci ders, kış döneminde seçilen sabit eşiğin yaza taşınamaması. Gelecekte mevsime duyarlı eşik, kayan başlangıçlı değerlendirme ve LEAD'de bina gruplu çapraz doğrulamayla seçim yapmayı öneriyoruz.");

  // 16 — Kapanış
  s = pres.addSlide({ masterName: "KAPAK", sectionTitle: "Sonuç" });
  s.addText("Teşekkürler", { placeholder: "title" });
  s.addText("Sorularınızı bekliyoruz", { placeholder: "body" });
  notes(s, "Ortak", "Dinlediğiniz için teşekkür ederiz. Kodla ilgili soruları ikimiz de yanıtlayabiliriz; veri hattı ve bölme için Dilara, modeller, LEAD ve demo için Şeyda ilk yanıtı verecek.");

  // Gizli yedek slaytlar: demo çökerse (docs/sunum/yedek/*.png)
  pres.addSection({ title: "Yedek (gizli)" });
  const files = fs.readdirSync(YEDEK).filter((f) => f.endsWith(".png")).sort();
  const label = { "01": "Talep Tahmini", "02": "Anomali Tespiti", "03": "Gerçek Etiketli Veri (LEAD)" };
  const hidden = [];
  files.forEach((f) => {
    s = content("Yedek (gizli)", `Yedek: ${label[f.slice(0, 2)]}${f.includes("grafik") ? " (grafik)" : ""}`);
    fitImage(s, path.join(YEDEK, f), { x: MX, y: TOP, w: W - 2 * MX, h: BOTTOM - TOP }, `Demo yedek ekran görüntüsü ${f}`);
    notes(s, "Şeyda", "Gizli yedek slayt: canlı demo çalışmazsa bu ekran görüntüsüyle aynı adım anlatılır. Görüntü demodaki kayıtlı sonuçları gösterir; yeni bir hesaplama içermez.");
    hidden.push(pres.slides.length);
  });

  // Gizli yedek: kod haritası (docs/sunum/kod_haritasi.md) — klasör yapısı, akış, model yükleme
  s = content("Yedek (gizli)", "Yedek: kod haritası");
  s.addText([
    { text: "Klasör yapısı", options: { bold: true, fontSize: 15, breakLine: true } },
    ...[["configs/", "config.yaml: tek ayar kaynağı"], ["src/datasets/", "household, eld, lead"],
        ["src/core/", "bölme, pencere, metrikler"], ["src/models/", "ağlar ve referanslar"],
        ["src/pipelines/", "eğitim ve değerlendirme"], ["app/", "Streamlit demo"],
        ["models/", "kayıtlı ağırlıklar (.pt)"], ["results/", "sonuç tabloları"]]
      .map(([dir, what], i, arr) => ({ text: `${dir}  ${what}`, options: { breakLine: i < arr.length - 1 } })),
  ], { x: MX, y: TOP, w: 2.8, h: 3.4, fontFace: FONT, fontSize: 13, color: COL.ink, valign: "top", margin: 4,
       paraSpaceAfter: 6, isTextBox: true, objectName: "klasor_yapisi" });
  const D = true;                                      // Dilara'nın anlatacağı dosya
  const steps = [
    ["1 Veri hazırlama", [["household/load.py", "ham dakikalık veriyi okur", D],
                          ["household/preprocess.py", "saatliğe indirger, boşluk doldurur, takvim", D],
                          ["eld/eld.py, lead/load.py", "şebeke ve LEAD verisi", false]]],
    ["2 Bölme ve ölçekleme", [["core/split.py", "kronolojik bölme (tarihler config'te)", D],
                              ["core/windows.py", `ölçekleyici yalnız train; ${N("lookback_f10_opt")} → ${N("horizon")} saat pencere`, D],
                              ["lead/splits.py", "bina bazında bölme", false]]],
    ["3 Model", [["models/baselines.py", "Persistence, SN24, SN168", D],
                 ["models/seq2seq.py, lstm.py", "final topluluğun üyeleri", false],
                 ["residual_detector.py", "tahmin artığı anomali skoru", false]]],
    ["4 Değerlendirme", [["core/metrics.py", "MAE, RMSE, MAPE*, R² (kW)", false],
                         ["anomaly_metrics.py", "olay F1 (core/)", false],
                         ["lead/evaluate.py", "alt tür bazında PR-AUC", false]]],
  ];
  const fx = MX + 3.0, fw = (W - fx - MX - 0.45) / 4;
  steps.forEach(([head, files], i) => {
    const x = fx + i * (fw + 0.15);
    s.addShape("roundRect", { x, y: TOP, w: fw, h: 3.3, fill: { color: COL.light }, line: { color: COL.light },
                              rectRadius: 0.08, objectName: "akis_karti" });
    const runs = [{ text: head, options: { bold: true, fontSize: 15, color: COL.final, breakLine: true } }];
    files.forEach(([file, what, dilara], j) => {
      runs.push({ text: file, options: { bold: true, breakLine: !dilara } });
      if (dilara) runs.push({ text: "  Dilara", options: { bold: true, color: COL.other, breakLine: true } });
      runs.push({ text: what, options: { color: COL.muted, breakLine: j < files.length - 1 } });
    });
    s.addText(runs, { x: x + 0.1, y: TOP + 0.1, w: fw - 0.2, h: 3.1, fontFace: FONT, fontSize: 12, color: COL.ink,
                      valign: "top", margin: 2, paraSpaceAfter: 4, isTextBox: true, objectName: "akis_metni" });
    if (i < steps.length - 1) {
      s.addText("→", { x: x + fw - 0.02, y: TOP + 1.45, w: 0.2, h: 0.4, fontFace: FONT, fontSize: 16, color: COL.muted,
                       align: "center", margin: 0, isTextBox: true });
    }
  });
  s.addText([
    { text: "Modelin yüklenmesi: ", options: { bold: true } },
    { text: "app/services.py → load_f13_models, models/F10-opt_best.pt ve F5-opt_best.pt dosyalarını okur; ölçek "
          + "istatistikleri checkpoint içindedir, eğitim yapılmaz. src/models/residual_detector.py → load_forecaster "
          + "aynı checkpoint'ten modeli kurar. " },
    { text: "Dilara", options: { bold: true, color: COL.other } },
    { text: " = veri hazırlama, bölme, ölçekleyici, referans modeller" },
  ], { x: MX, y: TOP + 3.75, w: W - 2 * MX, h: 1.0, fontFace: FONT, fontSize: 14, color: COL.ink, valign: "top",
       margin: 4, isTextBox: true, objectName: "model_yukleme" });
  notes(s, "Dilara ve Şeyda", "Gizli yedek slayt: koda hâkimiyet sorusunda açılır. Akış soldan sağa: veri hazırlama, kronolojik bölme ve ölçekleme, model, değerlendirme. Turuncu etiketli dosyaları (ham veriden saatliğe geçiş, kronolojik bölme, ölçekleyici, referans modeller) Dilara, modelleri ve LEAD'i Şeyda anlatır. Demo eğitim yapmaz; kayıtlı ağırlıkları load_f13_models ile yükler.");
  hidden.push(pres.slides.length);

  await pres.writeFile({ fileName: OUT });

  // Yedek slaytları gizle (<p:sld show="0">): pptxgenjs bu özelliği yazmadığı için kayıttan sonra eklenir.
  // createFolders: false → ZIP'e klasör kayıtları yazılmaz (bulut üzerinden açılırken sorun çıkarabiliyor).
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT), { createFolders: false });
  Object.keys(zip.files).filter((k) => zip.files[k].dir).forEach((k) => delete zip.files[k]);
  for (const n of hidden) {
    const name = `ppt/slides/slide${n}.xml`;
    const xml = await zip.file(name).async("string");
    zip.file(name, xml.replace("<p:sld ", '<p:sld show="0" '), { createFolders: false });
  }
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log(`${path.relative(ROOT, OUT)}: ${pres.slides.length} slayt (${hidden.length} gizli yedek)`);
}

main().catch((err) => { console.error(err); process.exit(1); });
