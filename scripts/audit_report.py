"""Final rapor denetimi: sayı–kaynak, atıf, şekil/tablo ve terim tutarlılığı (Prompt 5).

Kullanım: python scripts/audit_report.py

Girdi : docs/rapor/final_rapor.md (build_report_text.py çıktısı), results/ altındaki CSV'ler, docs/rapor/kaynakca.md
Çıktı : ekrana denetim özeti (docs/rapor/denetim.md bu çıktıyla elle değil, betikten alınan sayımlarla yazılır)

Neden: build_report_text.py her sayıyı kaynağından okur; bu betik aynı sayıları BAĞIMSIZ bir yoldan sınar.
Rapordaki her "<sayı><!-- kaynak: X.csv ... -->" çifti için sayı, X.csv dosyasının sayısal hücrelerinde
(yuvarlama toleransıyla; yüzde ve 100 katı da denenerek) aranır. Bulunamayanlar listelenir. Hiçbir model
eğitilmez, results/ değiştirilmez.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # yalnız `src` import'u için (diğer betikler gibi)
from src.core.config import PROJECT_ROOT                         # noqa: E402

RAPOR = PROJECT_ROOT / "docs" / "rapor"
REPORT = RAPOR / "final_rapor.md"

# "0,406<!-- kaynak: results/tables/x.csv ... -->" → sayı metni ve kaynak
PAIR = re.compile(r"(-?[\d.]+(?:,\d+)?)(?:'\w+)?<!-- kaynak: ([^>]*?) -->")
CSV = re.compile(r"((?:results|docs/rapor/tables)/[\w/.\-]+\.csv)")


def parse_tr(text):
    """Sayı metnini float'a çevirir: '34.589' → 34589, '0,406' → 0.406; İngilizce özet: '0.406', '26.0'."""
    if "," not in text and "." in text:
        whole, frac = text.lstrip("-").split(".", 1)
        if whole == "0" or len(frac) != 3 or "." in frac:      # ondalık nokta (İngilizce özet)
            return float(text) if "." not in frac else float(text.replace(".", ""))
    return float(text.replace(".", "").replace(",", "."))


def csv_values(path):
    """Bir CSV'deki bütün sayısal hücreler (metin hücrelerdeki sayılar dahil, ör. '{"w_L1": 1.0}')."""
    frame = pd.read_csv(PROJECT_ROOT / path)
    values = []
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_numeric_dtype(series):
            values += series.dropna().astype(float).tolist()
        else:
            for cell in series.dropna().astype(str):
                values += [float(x) for x in re.findall(r"-?\d+\.?\d*", cell)]
    return np.array(values)


def check_numbers(text):
    """Her sayı–kaynak çiftini kaynak CSV'de arar. Çıktı: (toplam, csv'li, bulunan, bulunamayanlar listesi)."""
    cache, missing, with_csv, found = {}, [], 0, 0
    pairs = PAIR.findall(text)
    for number, source in pairs:
        m = CSV.search(source)
        if not m or "betikle" in source:            # türetilmiş (oran, sayım) ya da config/data kaynağı
            continue
        with_csv += 1
        path = m.group(1)
        if path not in cache:
            cache[path] = csv_values(path)
        value = parse_tr(number)
        decimals = len(number.split(",")[1]) if "," in number else 0
        tol = 0.5 * 10 ** (-decimals) + 1e-9
        vals = cache[path]
        hit = any(np.any(np.abs(c - value) <= tol * (100 if k == 100 else 1)) for k, c in
                  ((1, vals), (100, vals * 100), (1, vals / 1000), (1, np.abs(vals))))
        if hit or (len(vals) and np.any(np.abs(np.abs(vals) * 100 - abs(value)) <= tol)):
            found += 1
        else:
            missing.append((number, source))
    return len(pairs), with_csv, found, missing


def uncovered_numbers(text):
    """Kaynak yorumu taşımayan sayılar (tablolar, başlıklar, atıf/şekil/tablo numaraları ve kimlikler hariç)."""
    body = text.split("\n[1] ")[0].split("## Özet", 1)[1]           # başlık bloğu (ders, öğrenci no) ve kaynakça hariç
    out = []
    for line in body.splitlines():
        if line.startswith(("|", "#", "![", "**Şekil", "**Tablo", "<!--")):
            continue
        clean = PAIR.sub("§", line)                                 # kaynak yorumlu sayılar kapsanmış sayılır
        clean = re.sub(r"<!--.*?-->", "", clean)
        clean = re.sub(r"\[\d+\]", "", clean)                       # atıf numaraları
        clean = re.sub(r"(Şekil|Tablo|Bölüm) \d+(\.\d+)?", "", clean)
        clean = re.sub(r"`[^`]*`", "", clean)                       # kod/dosya adları
        clean = re.sub(r"\b(F\d+|A\d|L\d|G\d|H\d|Hp\d|AS\d|R\d|SN\d+|P\d)[\w-]*", "", clean)   # model/kod adları
        clean = re.sub(r"\b[A-Z][\w-]*\d[\w-]*", "", clean)         # LEAD1.0, F10-opt, RTX 2050 vb.
        for m in re.finditer(r"(?<![\w-])\d+(?:[.,]\d+)?", clean):
            start = max(0, m.start() - 35)
            out.append((m.group(0), clean[start:m.end() + 25].strip()))
    return out


def citations(text):
    """Metindeki [n] atıfları ile kaynakça girişlerini karşılaştırır; numaraların ilk geçiş sırasını denetler."""
    body, _, refs = text.partition("\n[1] ")
    refs = "[1] " + refs
    entries = [int(n) for n in re.findall(r"^\[(\d+)\] ", refs, re.M)]
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", body)]
    first = list(dict.fromkeys(cited))
    return {"kaynakça girişi": len(entries), "metinde farklı atıf": len(set(cited)),
            "kaynakçada olmayan atıf": sorted(set(cited) - set(entries)),
            "metinde anılmayan kaynak": sorted(set(entries) - set(cited)),
            "ilk geçiş sırası doğru": first == sorted(first) and first == list(range(1, len(first) + 1))}


def figures_tables(text):
    """Her şekil/tablonun alt yazısı, metin içi anılışı ve numara sırası."""
    result = {}
    for kind in ("Şekil", "Tablo"):
        captions = [int(n) for n in re.findall(rf"^\*\*{kind} (\d+)\.\*\*", text, re.M)]
        mentions = re.findall(rf"(?<!\*\*){kind} (\d+)(?!\.\*\*)", re.sub(rf"!\[{kind} \d+\]", "", text))
        mentioned = {int(n) for n in mentions}
        first_mention = list(dict.fromkeys(int(n) for n in mentions))
        result[kind] = {"alt yazı": len(captions), "sıralı": captions == list(range(1, len(captions) + 1)),
                        "anılmayan": sorted(set(captions) - mentioned),
                        "alt yazısı olmayan anılış": sorted(mentioned - set(captions)),
                        "ilk anılış sırası doğru": first_mention == sorted(first_mention)}
    return result


TERMS = {
    "olay F1 / block_f1 / event F1": [r"olay F1", r"block_f1", r"event[ _]F1", r"event_f1"],
    "LSTM-Autoencoder / LSTM-AE": [r"LSTM-Autoencoder", r"LSTM-AE", r"LSTM otokodlayıcı"],
    "doğrulama / val (tek başına)": [r"doğrulama", r"\bval\b(?!-)", r"\bval'"],
    "Seasonal Naive / mevsimsel naif / SN168": [r"Seasonal Naive", r"mevsimsel naif", r"\bSN168\b"],
    "davranışsal / other": [r"davranışsal", r"`other`"],
    "donmuş okuma / frozen": [r"donmuş", r"\bfrozen\b"],
    "boşluk kenarı / gap_edge": [r"boşluk kenar", r"\bgap_edge\b"],
    "tahmin artığı / residual": [r"tahmin artığ", r"\bresidual\b"],
    "erken durdurma / early stopping": [r"erken durdurma", r"early stopping"],
    "seed / tohum": [r"\bseed", r"\btohum"],
}


def terms(text):
    """Aynı kavramın farklı adlarının kaç kez geçtiği (kaynakça ve HTML yorumları hariç)."""
    body = re.sub(r"<!--.*?-->", "", text.split("\n[1] ")[0], flags=re.S)
    return {name: {p: len(re.findall(p, body)) for p in pats} for name, pats in TERMS.items()}


def main():
    """Denetimi çalıştırır ve özeti yazdırır."""
    text = REPORT.read_text(encoding="utf-8")
    total, with_csv, found, missing = check_numbers(text)
    print(f"SAYI: {total} sayı–kaynak çifti; {with_csv} tanesi doğrudan CSV kaynaklı; {found} bulundu; "
          f"{len(missing)} bulunamadı")
    for number, source in missing:
        print(f"  BULUNAMADI: {number}  ←  {source}")
    unc = uncovered_numbers(text)
    print(f"KAYNAK YORUMSUZ SAYI (metin): {len(unc)}")
    for number, ctx in unc:
        print(f"  {number:>8} | {ctx}")
    print("ATIF:", citations(text))
    for kind, res in figures_tables(text).items():
        print(f"{kind.upper()}:", res)
    print("TERİMLER:")
    for name, counts in terms(text).items():
        print(f"  {name}: {counts}")


if __name__ == "__main__":
    main()
