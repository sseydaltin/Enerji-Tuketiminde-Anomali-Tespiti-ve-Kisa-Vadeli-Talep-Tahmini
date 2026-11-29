"""Final raporu Word (.docx) dosyasına çevirir: dersin öneri formu şablonu temel alınır.

Kullanım: python scripts/build_report_docx.py

Girdi : docs/rapor/final_rapor.md (build_report_text.py çıktısı), docs/rapor/figures/*.png,
        docs/oneri_formu/sablon.docx (hocanın şablonu; stiller, tema, sayfa başlığı buradan alınır)
Çıktı : docs/rapor/final_rapor.docx

Biçim (kullanıcı isteği): A4, 2,5 cm kenar boşlukları, Times New Roman, gövde 11 pt (tablolar 9 pt).
İlk sayfa formdaki gibi: proje başlığı, ekip tablosu (Ad Soyad · Numara · Görev), özet ve anahtar kelimeler.

Neden yalnız standart kütüphane: projede python-docx/pandoc yok; yeni kütüphane eklememek için .docx
(bir ZIP içindeki XML dosyaları) doğrudan yazılır. Şablonun styles/theme/header dosyaları aynen korunur;
yalnız word/document.xml yeniden yazılır, görseller ve sayfa numaralı alt bilgi eklenir.
Rapordaki sayılar burada değişmez: metin final_rapor.md'den olduğu gibi aktarılır, HTML kaynak yorumları atılır.
"""

import html
import re
import struct
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # yalnız `src` import'u için (diğer betikler gibi)
from src.core.config import PROJECT_ROOT                         # noqa: E402

RAPOR = PROJECT_ROOT / "docs" / "rapor"
TEMPLATE = PROJECT_ROOT / "docs" / "oneri_formu" / "sablon.docx"
SOURCE, OUTPUT = RAPOR / "final_rapor.md", RAPOR / "final_rapor.docx"

# Sayfa: A4 (twip = 1/1440 inç), 2,5 cm kenar boşluğu = 1417 twip
PAGE_W, PAGE_H, MARGIN = 11906, 16838, 1417
TEXT_W = PAGE_W - 2 * MARGIN                       # metin genişliği (twip)
EMU_PER_TWIP = 635                                 # görsel boyutu EMU cinsindendir
FONT = "Times New Roman"
BODY, TABLE, SMALL = 22, 18, 20                    # yarım punto: 11 pt gövde, 9 pt tablo, 10 pt alt yazı/kaynakça

TEAM = [  # rehber §9 (Şeyda ile kararlaştırılan metin) — görevler aynen
    ("Dilara YILDIRIM", "230290018", "Veri hazırlama, kronolojik bölme ve referans modeller; ilk demo uygulaması; "
     "literatür taraması ve kaynak doğrulama; final raporun hazırlanması ve sunum"),
    ("Şeyda ALTIN", "230290046", "Tahmin ve anomali modellerinin geliştirilmesi; şebeke ve LEAD deneyleri; "
     "test değerlendirmeleri; notebook'lar ve demo uygulamasının son hali"),
]
BULLET_NUM = 90                                    # numbering.xml'e eklenen madde işareti listesi kimliği


# --- Satır içi biçim ------------------------------------------------------------------------------
def run(text, size=BODY, bold=False, italic=False, underline=False, mono=False):
    """Tek bir metin parçası (w:r). Yazı tipi her parçada açıkça verilir (şablondaki gibi doğrudan biçim)."""
    font = "Consolas" if mono else FONT
    props = (f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:eastAsia="{font}" w:cs="{font}"/>'
             + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "")
             + ('<w:u w:val="single"/>' if underline else "")
             + f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/><w:lang w:val="tr-TR"/>')
    return f'<w:r><w:rPr>{props}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def inline(text, size=BODY, bold=False, italic=False):
    """Markdown satır içi biçimini (**kalın**, *eğik*, `kod`) w:r dizisine çevirir; HTML yorumlarını atar."""
    text = html.unescape(re.sub(r"<!--.*?-->", "", text))           # kaynakçadaki &amp; vb. tek kez kaçışlansın
    text = text.replace("MAPE*", "MAPE∗").replace("\\|", "|")   # MAPE* yıldızı eğik yazı sanılmasın
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|(?<![\w*])\*[^*\s][^*]*\*(?![\w*]))", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            out.append(inline(part[2:-2], size, True, italic))
        elif part.startswith("`"):
            out.append(run(part[1:-1].replace("∗", "*"), size - 2, bold, italic, mono=True))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append(inline(part[1:-1], size, bold, True))
        else:
            out.append(run(part.replace("∗", "*"), size, bold, italic))
    return "".join(out)


def para(content, align="both", before=0, after=120, line=276, keep_next=False, indent=None, numbering=None,
         outline=None, page_break=False):
    """Paragraf (w:p). align: both/left/center; line=276 → 1,15 satır aralığı."""
    props = ""
    if keep_next:
        props += "<w:keepNext/>"
    if page_break:
        props += "<w:pageBreakBefore/>"
    if numbering is not None:
        props += f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{numbering}"/></w:numPr>'
    props += f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>'
    if indent:
        props += indent
    props += f'<w:jc w:val="{align}"/>'
    if outline is not None:
        props += f'<w:outlineLvl w:val="{outline}"/>'
    return f"<w:p><w:pPr>{props}</w:pPr>{content}</w:p>"


def heading(text, level, page_break=False):
    """Bölüm başlığı: düzey 1 → 14 pt kalın, 2 → 12 pt kalın, 3 → 11 pt kalın eğik; gezinti bölmesi için outlineLvl."""
    size, italic = {1: (28, False), 2: (24, False), 3: (BODY, True)}[level]
    before = {1: 360, 2: 240, 3: 180}[level]
    return para(run(text, size, bold=True, italic=italic), align="left", before=before, after=120,
                keep_next=True, outline=level - 1, page_break=page_break)


def form_label(text):
    """Formdaki bölüm etiketi biçimi: Times New Roman, kalın, eğik, altı çizili (şablondaki 'Proje Başlığı')."""
    return para(run(text, 24, bold=True, italic=True, underline=True), align="left", before=120, after=120,
                keep_next=True)


# --- Tablolar ve görseller ------------------------------------------------------------------------
def cell(content, width, header=False):
    """Tablo hücresi; başlık satırı açık gri zeminli."""
    shade = '<w:shd w:val="clear" w:color="auto" w:fill="E7E6E6"/>' if header else ""
    return (f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shade}<w:vAlign w:val="center"/></w:tcPr>'
            f"{content}</w:tc>")


def table(rows, size=TABLE, widths=None):
    """rows: [[metin, ...], ...]; ilk satır başlık. Sütun genişlikleri metin uzunluğuna göre (toplam = metin genişliği)."""
    ncol = len(rows[0])
    if ncol >= 9 and size == TABLE:
        size = 16                                  # çok sütunlu tablolarda 8 pt (başlıklar sözcük ortasından bölünmesin)
    if widths is None:
        # Sütun ağırlığı: hücre uzunluğu (en çok 40 karakter) ile sütundaki en uzun sözcükten büyüğü;
        # böylece kısa başlıklı sütunlar ("Kod", "Veri") sözcük ortasından bölünmez.
        texts = [[re.sub(r"<!--.*?-->|[*`]", "", r[i]) for r in rows] for i in range(ncol)]
        weights = [max(0.6 * min(max(len(t) for t in col), 40), 1.3 * max(len(w) for t in col for w in t.split() or [""]) + 4)   # +4: hücre iç boşluğu, kalın başlık
                   for col in texts]
        widths = [int(TEXT_W * x / sum(weights)) for x in weights]
        widths[-1] = TEXT_W - sum(widths[:-1])
    border = "".join(f'<w:{b} w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
                     for b in ("top", "left", "bottom", "right", "insideH", "insideV"))
    xml = (f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:tblBorders>{border}</w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="60" w:type="dxa"/>'
           '<w:right w:w="60" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
           + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>")
    for r_i, row in enumerate(rows):
        head = r_i == 0
        tr = '<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>' if head else "<w:trPr><w:cantSplit/></w:trPr>"
        # Uzun tablolar sayfa arasında bölünebilir (başlık satırı yeni sayfada tekrarlanır: tblHeader).
        # "Sonrakiyle birlikte tut" yalnız iki yerde: başlık satırı ilk veri satırıyla (alt yazı + başlık + ilk satır
        # aynı sayfada) ve son üç satır kendi aralarında (son 2 satır tek başına sonraki sayfaya kalmaz).
        n = len(rows)
        keep = r_i == 0 or (n - 3 <= r_i < n - 1)
        cells = "".join(cell(para(inline(t.strip(), size, bold=head), align="left", after=0, line=240,
                                  keep_next=keep), w, head)
                        for t, w in zip(row, widths))
        xml += f"<w:tr>{tr}{cells}</w:tr>"
    return xml + "</w:tbl>"


def png_size(path):
    """PNG başlığından piksel boyutu (genişlik, yükseklik)."""
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def image(rel_id, path, number):
    """Satır içi görsel: metin genişliğine sığdırılır, yükseklik sayfanın yarısını aşmaz (en-boy oranı korunur)."""
    w_px, h_px = png_size(path)
    width = TEXT_W * EMU_PER_TWIP
    height = int(width * h_px / w_px)
    max_h = int((PAGE_H - 2 * MARGIN) * EMU_PER_TWIP * 0.55)
    if height > max_h:
        width, height = int(width * max_h / height), max_h
    graphic = (
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{number}" name="{path.name}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width}" cy="{height}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>')
    drawing = (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
               f'<wp:extent cx="{width}" cy="{height}"/><wp:docPr id="{number}" name="Şekil {number}"/>'
               f"{graphic}</wp:inline></w:drawing></w:r>")
    return para(drawing, align="center", before=120, after=60, keep_next=True)


# --- Markdown → gövde ------------------------------------------------------------------------------
def split_row(line):
    """'| a | b |' → ['a', 'b']; kaçışlı dikey çizgi (\\|) hücre ayırıcı sayılmaz."""
    cells = re.split(r"(?<!\\)\|", line.strip())[1:-1]
    return [c.strip() for c in cells]


def body_from_markdown(md, media):
    """final_rapor.md'yi gövde XML'ine çevirir. media: [(rel_id, Path)] listesine görseller eklenir.

    Başlık bloğu (# başlık, ders satırı, yazarlar) ve Özet/Abstract ilk sayfalarda ayrıca kurulur.
    """
    md = re.sub(r"<!--(?:(?!-->).)*?-->\n", "", md, flags=re.S)          # yalnız yorumdan oluşan satırlar
    lines = md.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("## 1. "))
    lines = lines[start:]
    out, i, fig_no = [], 0, 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("## "):
            title = line[3:].strip()
            out.append(heading(title, 1))                 # bölümler sayfa sonu zorlamadan akar (yarı boş sayfa olmasın)
        elif line.startswith("### "):
            out.append(heading(line[4:].strip(), 2))
        elif line.startswith("!["):
            path = RAPOR / re.search(r"\((figures/[^)]+)\)", line).group(1)
            fig_no += 1
            rel = f"rIdImg{fig_no}"
            media.append((rel, path))
            out.append(image(rel, path, fig_no))
        elif line.startswith("**Şekil "):
            out.append(para(inline(line, SMALL), align="center", after=200))
        elif line.startswith("**Tablo "):
            out.append(para(inline(line, SMALL), align="left", before=120, after=60, keep_next=True))
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s\-:|]+\|$", lines[i]):          # ayırıcı satır (|---|) atlanır
                    rows.append(split_row(lines[i]))
                i += 1
            out.append(table(rows))
            out.append(para("", after=120))
            continue
        elif re.match(r"^- ", line):
            out.append(para(inline(line[2:]), numbering=BULLET_NUM, after=60,
                            indent='<w:ind w:left="567" w:hanging="283"/>'))
        elif re.match(r"^\d+\. ", line):
            num, text = line.split(". ", 1)
            out.append(para(run(f"{num}. ") + inline(text), after=60, indent='<w:ind w:left="567" w:hanging="283"/>'))
        elif re.match(r"^\[\d+\] ", line):                                  # IEEE kaynakça: asılı girinti
            out.append(para(inline(line, SMALL), align="left", after=40, line=240,   # girişler arası 2 pt
                            indent='<w:ind w:left="567" w:hanging="567"/>'))
        else:
            out.append(para(inline(line)))
        i += 1
    return "".join(out)


def front_matter(md):
    """İlk sayfa (formdaki gibi): proje başlığı, ekip tablosu, Özet ve anahtar kelimeler; ikinci sayfa: Abstract."""
    title = re.search(r"^# (.+)$", md, re.M).group(1).strip()
    course = re.search(r"^\*\*(YMÜ425.+?)\*\*$", md, re.M).group(1)

    def section(name):
        part = md.split(f"## {name}\n", 1)[1].split("\n## ", 1)[0]
        paras = [p.strip() for p in re.sub(r"<!--.*?-->", "", part, flags=re.S).split("\n\n") if p.strip()]
        return paras[0], paras[1]                                          # özet paragrafı, anahtar kelimeler

    ozet, ozet_kw = section("Özet")
    abstract, abstract_kw = section("Abstract")
    widths = [int(TEXT_W * 0.24), int(TEXT_W * 0.18)]
    widths.append(TEXT_W - sum(widths))
    xml = form_label("Proje Başlığı")
    xml += para(run(title, 32, bold=True), align="center", before=120, after=120)
    xml += para(run(course, SMALL, italic=True), align="center", after=240)
    xml += form_label("Proje Ekibi")
    xml += table([["Öğrenci Adı/Soyadı", "Öğrenci Numarası", "Projedeki Görevi"]] + [list(t) for t in TEAM],
                 size=SMALL, widths=widths)
    xml += para("", after=120)
    xml += form_label("Özet")
    xml += para(inline(ozet))
    xml += para(inline(ozet_kw), align="left")
    xml += heading("Abstract", 1, page_break=True)
    xml += para(inline(abstract))
    xml += para(inline(abstract_kw), align="left")
    return xml


# --- Paket -----------------------------------------------------------------------------------------
FOOTER = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
          f'<w:r><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}"/><w:sz w:val="{SMALL}"/></w:rPr>'
          '<w:fldChar w:fldCharType="begin"/></w:r>'
          f'<w:r><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}"/><w:sz w:val="{SMALL}"/></w:rPr>'
          '<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          f'<w:r><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}"/><w:sz w:val="{SMALL}"/></w:rPr>'
          '<w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')

BULLET_XML = (f'<w:abstractNum w:abstractNumId="{BULLET_NUM}"><w:multiLevelType w:val="singleLevel"/>'
              '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/>'
              '<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="567" w:hanging="283"/></w:pPr>'
              f'<w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}"/></w:rPr></w:lvl></w:abstractNum>')


def build():
    """Şablonu okur, gövdeyi yazar, görselleri ve alt bilgiyi ekler, .docx'i kaydeder."""
    md = SOURCE.read_text(encoding="utf-8")
    media = []
    body = front_matter(md) + body_from_markdown(md, media)
    sect = ('<w:sectPr><w:headerReference w:type="default" r:id="rId7"/>'
            '<w:footerReference w:type="default" r:id="rIdFooter1"/>'
            f'<w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}"/>'
            f'<w:pgMar w:top="{MARGIN}" w:right="{MARGIN}" w:bottom="{MARGIN}" w:left="{MARGIN}" '
            'w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>')

    src = zipfile.ZipFile(TEMPLATE)
    doc = src.read("word/document.xml").decode("utf-8")
    root_open = doc[:doc.index("<w:body>")]                                # şablonun ad alanı bildirimleri
    if "xmlns:wp=" not in root_open:
        root_open = root_open.replace("<w:document ", '<w:document xmlns:wp="http://schemas.openxmlformats.org/'
                                      'drawingml/2006/wordprocessingDrawing" ', 1)
    document = f"{root_open}<w:body>{body}{sect}</w:body></w:document>"

    rels = src.read("word/_rels/document.xml.rels").decode("utf-8")
    extra = ('<Relationship Id="rIdFooter1" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
             'relationships/footer" Target="footer1.xml"/>')
    for rel_id, path in media:
        extra += (f'<Relationship Id="{rel_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                  f'relationships/image" Target="media/{path.name}"/>')
    rels = rels.replace("</Relationships>", extra + "</Relationships>")

    types = src.read("[Content_Types].xml").decode("utf-8")
    if 'Extension="png"' not in types:
        types = types.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)
    types = types.replace("</Types>", '<Override PartName="/word/footer1.xml" ContentType="application/'
                          'vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')

    numbering = src.read("word/numbering.xml").decode("utf-8")
    first_num = numbering.index("<w:num ")                                 # abstractNum'lar num'lardan önce gelmeli
    numbering = numbering[:first_num] + BULLET_XML + numbering[first_num:]
    numbering = numbering.replace("</w:numbering>", f'<w:num w:numId="{BULLET_NUM}"><w:abstractNumId '
                                  f'w:val="{BULLET_NUM}"/></w:num></w:numbering>')

    header = src.read("word/header1.xml").decode("utf-8").replace("PROJE ÖNERİ FORMU", "PROJE RAPORU")

    replaced = {"word/document.xml": document, "word/_rels/document.xml.rels": rels,
                "[Content_Types].xml": types, "word/numbering.xml": numbering, "word/header1.xml": header}
    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as out:
        for item in src.infolist():
            if item.filename.endswith("/"):
                continue
            out.writestr(item.filename, replaced.get(item.filename, src.read(item.filename)))
        out.writestr("word/footer1.xml", FOOTER)
        for _, path in media:
            out.write(path, f"word/media/{path.name}")
    print(f"{OUTPUT.relative_to(PROJECT_ROOT)}: {len(media)} görsel, {body.count('<w:tbl>')} tablo")


if __name__ == "__main__":
    build()
