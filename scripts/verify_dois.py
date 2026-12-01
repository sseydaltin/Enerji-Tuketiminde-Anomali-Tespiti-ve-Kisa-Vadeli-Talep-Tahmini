"""Kaynak künyelerini DOI kayıtlarıyla doğrular ve IEEE kaynakçasını üretir.

Kullanım:
    python scripts/verify_dois.py [--ozet-ham <repo DIŞI json yolu>]

Girdi : docs/rapor/kaynak_adaylari.csv (anahtar, kaynak_belge, doi, url, baslik, ilk_yazar, yil, ham_kunye)
Çıktı : docs/rapor/kaynak_dogrulama.csv (karşılaştırma sonuçları) ve docs/rapor/kaynakca.md (IEEE).

Nasıl çalışır:
- DOI önce Crossref'te (https://api.crossref.org/works/<DOI>) aranır; bulunamazsa DataCite'ta
  (https://api.datacite.org/dois/<DOI>; UCI veri setleri ve arXiv DOI'leri DataCite'tadır).
- Kayıttaki başlık, ilk yazar ve yıl bizim künyemizle karşılaştırılır. Başlık uyuşmazsa DOI yanlış
  sayılır ve kaynak "doğrulanamadı" listesine gider. Başlık uyuşup yazar/yıl uyuşmazsa künye kayıttaki
  bilgiyle düzeltilir ("düzeltildi").
- IEEE künyesi elle değil, kayıttaki alanlardan üretilir (yazım hatası olmasın diye).
- DOI'si olmayan kaynaklarda (Kaggle, GitHub, NeurIPS bildirileri) resmi URL'ye erişilebildiği denetlenir ve
  erişim tarihi yazılır.
- --ozet-ham verilirse, okunabilen özetler (Crossref, yoksa OpenAlex) özet yazımı için bu dosyaya kaydedilir.
  Özet metinleri telif nedeniyle repoya yazılmaz; yol repo dışında olmalıdır.
- Kişisel bilgi (e-posta vb.) hiçbir isteğe eklenmez.
- Girdideki `karar` sütunu: "çıkarıldı – yıl kuralı" olan kaynaklar yine doğrulanır ama kaynakçaya alınmaz
  (CSV'de işaretli kalır; rapor_plani.md "Kaynak yılı kuralı"). `elle_kunye` doluysa (DOI kaydında olmayan basılı
  sayı bilgisi gibi) IEEE künyesi olarak o kullanılır; kaynağı CSV notunda yazılıdır.
"""

import argparse
import csv
import html
import json
import re
import sys
import time
import unicodedata
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # yalnız `src` import'u için (diğer betikler gibi)
from src.core.config import PROJECT_ROOT                         # noqa: E402

INPUT = PROJECT_ROOT / "docs" / "rapor" / "kaynak_adaylari.csv"
OUT_CSV = PROJECT_ROOT / "docs" / "rapor" / "kaynak_dogrulama.csv"
OUT_MD = PROJECT_ROOT / "docs" / "rapor" / "kaynakca.md"
HEADERS = {"User-Agent": "enerji-rapor-kaynak-dogrulama/1.0"}   # e-posta vb. kişisel bilgi YOK
TITLE_THRESHOLD = 0.85                                          # başlık benzerliği eşiği (difflib oranı)
TODAY = date.today().isoformat()


# --- Metin yardımcıları ------------------------------------------------------------------------
def normalize(text):
    """Karşılaştırma için: küçük harf, aksan yok, yalnız harf/rakam/boşluk. 'Hébrail' → 'hebrail'."""
    text = unicodedata.normalize("NFKD", html.unescape(text or ""))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("ı", "i")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def strip_tags(text):
    """Crossref başlık/özetlerindeki JATS/HTML etiketlerini kaldırır."""
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(text or "")).split())


def title_similarity(ours, theirs):
    """Başlık benzerliği [0, 1]. Biri diğerini içeriyorsa (alt başlık farkı) 1 sayılır."""
    a, b = normalize(ours), normalize(theirs)
    if not a or not b:
        return 0.0
    short, long_ = sorted((a, b), key=len)
    if short in long_ and len(short) >= 0.6 * len(long_):          # alt başlık farkı; çok kısa başlık yetmez
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def initials(given):
    """IEEE yazar baş harfleri: 'Thanyapisit' → 'T.', 'Hong-Kyu' → 'H.-K.', 'D. L.' → 'D. L.'"""
    parts = []
    for word in (given or "").replace(".", " ").split():
        parts.append("-".join(p[0] + "." for p in word.split("-") if p))
    return " ".join(parts)


def ieee_authors(authors):
    """[(ad, soyad)] → IEEE yazar dizgesi; 6'dan fazla yazarda ilk yazar + 'et al.'"""
    names = [f"{initials(g)} {f}".strip() for g, f in authors if f]
    if not names:
        return ""
    if len(names) > 6:
        return f"{names[0]} *et al.*"
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + ", and " + names[-1]


# --- Kayıt sorguları -----------------------------------------------------------------------------
def year_of(part):
    """Crossref tarih nesnesinden yıl ({'date-parts': [[2022, 3]]} → 2022)."""
    try:
        return int(part["date-parts"][0][0])
    except (KeyError, IndexError, TypeError):
        return None


def from_crossref(doi):
    """Crossref kaydı → ortak sözlük. Bulunamazsa None."""
    r = requests.get(f"https://api.crossref.org/works/{doi}", headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return None
    m = r.json()["message"]
    years = {y for y in (year_of(m.get(k)) for k in ("issued", "published-print", "published-online")) if y}
    return {
        "kayit_kaynagi": "crossref",
        "baslik": strip_tags((m.get("title") or [""])[0])
        + (": " + strip_tags(m["subtitle"][0]) if m.get("subtitle") else ""),   # "LEAD1.0" + alt başlık
        "yazarlar": [(a.get("given", ""), a.get("family") or a.get("name", "")) for a in m.get("author", [])],
        "yil_ieee": year_of(m.get("published-print")) or year_of(m.get("issued")),
        "yillar": years,
        "dergi": (m.get("container-title") or [""])[0],
        "cilt": m.get("volume", ""), "sayi": m.get("issue", ""), "sayfa": m.get("page", ""),
        "makale_no": m.get("article-number", ""), "tur": m.get("type", ""),
        "yayinci": m.get("publisher", ""),
        "ozet": strip_tags(m.get("abstract", "")),
    }


def from_datacite(doi):
    """DataCite kaydı (UCI veri setleri, arXiv) → ortak sözlük. Bulunamazsa None."""
    r = requests.get(f"https://api.datacite.org/dois/{doi}", headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return None
    a = r.json()["data"]["attributes"]
    authors = []
    for c in a.get("creators", []):
        if "," in c.get("name", "") and " " in c.get("familyName", ""):
            c = {"name": c["name"]}                 # bozuk kayıt: birden çok kişi tek alanda (ör. IHEPC)
        if c.get("familyName"):
            authors.append((c.get("givenName", ""), c["familyName"]))
        else:                                       # "Georges Hebrail, Alice Berard" gibi tek alanlı kayıt
            for name in re.split(r",\s*| and ", c.get("name", "")):
                bits = name.split()
                if bits:
                    authors.append((" ".join(bits[:-1]), bits[-1]))
    year = a.get("publicationYear")
    desc = [d.get("description", "") for d in a.get("descriptions", []) if d.get("descriptionType") == "Abstract"]
    return {
        "kayit_kaynagi": "datacite",
        "baslik": (a.get("titles") or [{}])[0].get("title", ""),
        "yazarlar": authors, "yil_ieee": int(year) if year else None, "yillar": {int(year)} if year else set(),
        "dergi": "", "cilt": "", "sayi": "", "sayfa": "", "makale_no": "",
        "tur": (a.get("types") or {}).get("resourceTypeGeneral", "").lower(), "yayinci": a.get("publisher", ""),
        "ozet": strip_tags(desc[0]) if desc else "",
    }


def openalex_abstract(doi):
    """OpenAlex 'abstract_inverted_index' → düz metin (Crossref'te özet yoksa). Bulunamazsa ''."""
    r = requests.get(f"https://api.openalex.org/works/https://doi.org/{doi}", headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return ""
    index = r.json().get("abstract_inverted_index") or {}
    words = sorted((pos, word) for word, positions in index.items() for pos in positions)
    return " ".join(word for _, word in words)


def url_reachable(url):
    """Resmi URL'ye erişilebiliyor mu (HTTP 2xx/3xx)? Çıktı: (erişildi mi, kod, sayfa metni)."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=30, allow_redirects=True)
        return r.status_code < 400, r.status_code, r.text if "html" in r.headers.get("content-type", "") else ""
    except requests.RequestException as exc:
        return False, type(exc).__name__, ""


def citation_meta(page):
    """Sayfadaki Google Scholar meta etiketleri (NeurIPS vb.): citation_title / author / date / sayfalar."""
    meta = {}
    for name, value in re.findall(r'<meta\s+name="(citation_[a-z_]+)"\s+content="([^"]*)"', page):
        meta.setdefault(name, []).append(html.unescape(value))
    if "citation_title" not in meta:
        return None
    authors = []
    for a in meta.get("citation_author", []):                     # "Soyad, Ad" veya "Ad Soyad"
        family, _, given = a.partition(", ") if ", " in a else (a.split()[-1], "", " ".join(a.split()[:-1]))
        authors.append((given, family))
    year = re.search(r"(19|20)\d\d", (meta.get("citation_publication_date") or meta.get("citation_date") or [""])[0])
    venue = (meta.get("citation_conference_title") or meta.get("citation_journal_title") or [""])[0]
    first, last = (meta.get("citation_firstpage") or [""])[0], (meta.get("citation_lastpage") or [""])[0]
    return {"baslik": meta["citation_title"][0], "yazarlar": authors, "yil": year.group(0) if year else "",
            "dergi": venue, "sayfa": f"{first}–{last}" if first and last else ""}


# --- IEEE künyesi -------------------------------------------------------------------------------
def ieee_entry(rec, doi):
    """Kayıttan IEEE künyesi (Markdown; dergi/kitap adı italik)."""
    au, title, year = ieee_authors(rec["yazarlar"]), rec["baslik"], rec["yil_ieee"]
    if rec["kayit_kaynagi"] == "datacite":
        if "arxiv" in rec["yayinci"].lower():
            arxiv_id = doi.split("arXiv.")[-1]
            return f'{au}, "{title}," arXiv:{arxiv_id}, {year}, doi: {doi}.'
        return f'{au}, "{title}," {rec["yayinci"]}, {year}, doi: {doi}.'     # veri seti
    parts = [f'{au}, "{title},"']
    venue = rec["dergi"]
    if rec["tur"] in ("proceedings-article", "book-chapter"):
        parts.append(f"in *{venue}*," if venue else "")
        parts.append(f"{year},")
        if rec["sayfa"]:
            parts.append(f"pp. {rec['sayfa'].replace('-', '–')},")
    else:
        parts.append(f"*{venue}*," if venue else f"{rec['yayinci']},")
        if rec["cilt"]:
            parts.append(f"vol. {rec['cilt']},")
        if rec["sayi"]:
            parts.append(f"no. {rec['sayi']},")
        if rec["sayfa"] == "1-1" and not rec["cilt"]:
            parts.append("early access,")                               # IEEE erken erişim kaydı
        elif rec["sayfa"] and "-" not in rec["sayfa"]:                 # tek sayı = makale no (Elsevier vb.)
            parts.append(f"Art. no. {rec['sayfa']},")
        elif rec["sayfa"]:
            parts.append(f"pp. {rec['sayfa'].replace('-', '–')},")
        elif rec["makale_no"]:
            parts.append(f"Art. no. {rec['makale_no']},")
        parts.append(f"{year},")
    parts.append(f"doi: {doi}.")
    return " ".join(p for p in parts if p)


# --- Ana akış ------------------------------------------------------------------------------------
def check(row):
    """Bir aday satırını doğrular. Çıktı: (sonuç satırı sözlüğü, kayıt veya None)."""
    out = {k: row[k] for k in ("anahtar", "kaynak_belge", "doi", "url")}
    out.update(bizim_baslik=row["baslik"], bizim_ilk_yazar=row["ilk_yazar"], bizim_yil=row["yil"], erisim_tarihi="")
    if not row["doi"]:
        ok, code, page = url_reachable(row["url"]) if row["url"] else (False, "URL yok", "")
        meta = citation_meta(page) if ok else None
        out.update(doi_bulundu="", yazar_eslesti="", yil_eslesti="", erisim_tarihi=TODAY,
                   durum="url_dogrulandi" if ok else "url_erisilemedi", not_=f"HTTP {code}")
        if meta:                                                    # sayfa künyesiyle karşılaştır
            sim = title_similarity(row["baslik"], meta["baslik"])
            out.update(baslik_eslesti=sim >= TITLE_THRESHOLD, baslik_benzerlik=round(sim, 3),
                       kayit_baslik=meta["baslik"], kayit_ilk_yazar=meta["yazarlar"][0][1] if meta["yazarlar"] else "",
                       kayit_yil=meta["yil"], not_=f"HTTP {code}; künye sayfa meta etiketlerinden")
            if sim < TITLE_THRESHOLD:
                out["durum"] = "url_erisilemedi"
                out["not_"] += "; başlık sayfayla uyuşmuyor"
        out["_meta"] = meta
        return out, None
    rec = from_crossref(row["doi"]) or from_datacite(row["doi"])
    if rec is None:
        out.update(doi_bulundu=False, baslik_eslesti="", yazar_eslesti="", yil_eslesti="",
                   durum="dogrulanamadi", not_="DOI Crossref ve DataCite'ta bulunamadı")
        return out, None
    sim = title_similarity(row["baslik"], rec["baslik"])
    first = rec["yazarlar"][0][1] if rec["yazarlar"] else ""
    ours = normalize(row["ilk_yazar"])
    author_ok = bool(ours) and (ours == normalize(first) or ours in normalize(first).split()
                                or normalize(first) in ours)
    year_ok = row["yil"].isdigit() and int(row["yil"]) in rec["yillar"]
    title_ok = sim >= TITLE_THRESHOLD
    if not title_ok:
        durum, note = "dogrulanamadi", "başlık kayıtla uyuşmuyor (DOI yanlış olabilir)"
    elif author_ok and year_ok:
        durum, note = "dogrulandi", ""
    else:
        fixes = [] if author_ok else [f"ilk yazar {row['ilk_yazar'] or '?'} → {first}"]
        if not year_ok:
            fixes.append(f"yıl {row['yil'] or '?'} → {sorted(rec['yillar'])}")
        durum, note = "duzeltildi", "künye kayıttan alındı: " + "; ".join(fixes)
    out.update(doi_bulundu=True, kayit_kaynagi=rec["kayit_kaynagi"], baslik_eslesti=title_ok,
               baslik_benzerlik=round(sim, 3), yazar_eslesti=author_ok, yil_eslesti=year_ok,
               kayit_baslik=rec["baslik"], kayit_ilk_yazar=first, kayit_yil=",".join(map(str, sorted(rec["yillar"]))),
               dergi=rec["dergi"], cilt=rec["cilt"], sayi=rec["sayi"], sayfa=rec["sayfa"], makale_no=rec["makale_no"],
               tur=rec["tur"], durum=durum, not_=note)
    return out, rec


def main():
    """Bütün adayları doğrular; CSV ve IEEE kaynakçasını yazar."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ozet-ham", default="", help="okunabilen özetlerin yazılacağı JSON (repo DIŞINDA)")
    args = parser.parse_args()
    if args.ozet_ham and PROJECT_ROOT in Path(args.ozet_ham).resolve().parents:
        raise SystemExit("--ozet-ham repo dışında olmalı (özet metinleri telifli).")
    rows = list(csv.DictReader(open(INPUT, encoding="utf-8")))
    results, entries, abstracts, seen = [], {}, {}, {}
    for row in rows:
        out, rec = check(row)
        doi = row["doi"].lower()
        if doi:
            seen.setdefault(doi, []).append(row["anahtar"])
        out["karar"] = row.get("karar", "")
        if row.get("elle_kunye"):                                  # DOI kaydında olmayan basılı sayı bilgisi
            out["not_"] = ("DOI kaydı yalnız erken erişim yılını veriyor; künye basılı sayıdan "
                           "(yayımcı PDF başlığı, elle)")
        removed = out["karar"].startswith("çıkarıldı")
        if rec is not None and out["durum"] != "dogrulanamadi" and doi not in entries and not removed:
            entries[doi] = (row["anahtar"], row.get("elle_kunye") or ieee_entry(rec, row["doi"]))
            if args.ozet_ham:
                text, src = rec["ozet"], rec["kayit_kaynagi"]
                if not text:
                    text, src = openalex_abstract(row["doi"]), "openalex"
                abstracts[row["anahtar"]] = {"doi": row["doi"], "kaynak": src if text else "", "ozet": text,
                                             "baslik": rec["baslik"]}
        results.append(out)
        print(f"{row['anahtar']:5} {out['durum']:16} {out.get('not_', '')}")
        time.sleep(0.15)                                          # API'lere nazik davran
    for r in results:                                             # aynı DOI'li satırları işaretle
        same = seen.get(r["doi"].lower(), []) if r["doi"] else []
        r["ayni_doi"] = ",".join(k for k in same if k != r["anahtar"])

    cols = ["anahtar", "kaynak_belge", "doi", "url", "erisim_tarihi", "doi_bulundu", "kayit_kaynagi",
            "baslik_eslesti", "baslik_benzerlik", "yazar_eslesti", "yil_eslesti", "bizim_baslik", "kayit_baslik",
            "bizim_ilk_yazar", "kayit_ilk_yazar", "bizim_yil", "kayit_yil", "dergi", "cilt", "sayi", "sayfa",
            "makale_no", "tur", "durum", "karar", "ayni_doi", "not_"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow({c: r.get(c, "") for c in cols})

    by_key = {r["anahtar"]: r for r in results}
    src_rows = {r["anahtar"]: r for r in rows}
    lines = ["# Kaynakça (IEEE) — doğrulanmış kaynaklar", "",
             f"`python scripts/verify_dois.py` ile {TODAY} tarihinde üretildi. Künyeler Crossref/DataCite kaydından "
             "alınmıştır (elle yazılmadı). Numaralar geçicidir: raporda IEEE kuralı gereği **metindeki ilk atıf "
             "sırasına** göre yeniden numaralanacak. Dergi adları kayıttaki tam adlarıdır.", "",
             "## DOI ile doğrulanan kaynaklar", ""]
    for i, (doi, (key, entry)) in enumerate(entries.items(), start=1):
        flag = ""
        if by_key[key]["durum"] == "duzeltildi":
            flag = (" *(künye basılı sayıdan; DOI kaydı yalnız erken erişim)*" if src_rows[key].get("elle_kunye")
                    else " *(künye kayıttan düzeltildi)*")
        flag += f" *({by_key[key]['karar']})*" if by_key[key]["karar"] else ""
        lines.append(f"[{i}] {entry} <!-- {key} -->{flag}")
    lines += ["", "## DOI'si olmayan kaynaklar (resmi URL, erişim tarihiyle)", ""]
    src_rows = {r["anahtar"]: r for r in rows}
    k = len(entries)
    for r in results:
        if not r["doi"] and r["durum"] == "url_dogrulandi" and not r["karar"].startswith("çıkarıldı"):
            k += 1
            meta = r.get("_meta")
            if meta:                                                # NeurIPS vb.: künye sayfa meta etiketlerinden
                base = f'{ieee_authors(meta["yazarlar"])}, "{meta["baslik"]}," in *{meta["dergi"]}*, {meta["yil"]}'
                base += f', pp. {meta["sayfa"]}' if meta["sayfa"] else ""
            else:                                                   # bizim künyemiz, çevrimiçi kısmı atılarak
                base = src_rows[r["anahtar"]]["ham_kunye"] or f'"{src_rows[r["anahtar"]]["baslik"]}"'
                base = re.split(r"\s*\[(?:Online|Çevrimiçi)\]", base)[0]
            base = base.rstrip(". ")
            lines.append(f"[{k}] {base}. [Online]. Available: {r['url']} (Erişim: {r['erisim_tarihi']}) "
                         f"<!-- {r['anahtar']} -->")
    lines += ["", "## Doğrulanamayanlar (kaynakçaya ALINMADI)", "",
              "| Anahtar | Bizim künye (başlık) | DOI / URL | Neden |", "|---|---|---|---|"]
    for r in results:
        if r["durum"] in ("dogrulanamadi", "url_erisilemedi"):
            lines.append(f"| {r['anahtar']} | {r['bizim_baslik']} | {r['doi'] or r['url']} | {r.get('not_', '')} |")
    lines += ["", "## Yıl kuralıyla çıkarılanlar (kaynakçaya ALINMADI; CSV'de işaretli)", "",
              "| Anahtar | Başlık | Yıl | Ayrıntı |", "|---|---|---|---|"]
    for r in results:
        if r["karar"].startswith("çıkarıldı"):
            lines.append(f"| {r['anahtar']} | {r.get('kayit_baslik') or r['bizim_baslik']} | "
                         f"{r.get('kayit_yil') or r['bizim_yil']} | {r['karar']} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.ozet_ham:
        Path(args.ozet_ham).write_text(json.dumps(abstracts, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {}
    for r in results:
        counts[r["durum"]] = counts.get(r["durum"], 0) + 1
    print("Özet:", counts, f"| benzersiz DOI'li kaynak: {len(entries)}")


if __name__ == "__main__":
    main()
