"""Sunumda kullanılan sayıları rapordaki kaynaktan dışa aktarır (sunumda elle sayı yazılmasın diye).

Kullanım: python scripts/export_presentation_numbers.py

Girdi : scripts/build_report_text.py içindeki numbers() — raporun bütün sayıları, her biri kaynağıyla
Çıktı : docs/sunum/sunum_sayilar.json  {ad: {"tr": "0,406", "kaynak": "results/..."}}

Neden: Sunum (docs/sunum/build_presentation.js) sayıları bu dosyadan okur; böylece rapor ve sunum aynı
sayıyı aynı biçimde (Türkçe ondalık virgül) gösterir. Hiçbir model eğitilmez, results/ değiştirilmez.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.core.config import PROJECT_ROOT                         # noqa: E402
from build_report_text import fmt, numbers                       # noqa: E402

OUTPUT = PROJECT_ROOT / "docs" / "sunum" / "sunum_sayilar.json"


def main():
    """Bütün rapor sayılarını Türkçe biçimiyle ve kaynağıyla JSON'a yazar."""
    nums = numbers()
    out = {name: {"tr": fmt(value, digits), "kaynak": source} for name, (value, digits, source) in nums.items()}
    OUTPUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{OUTPUT.relative_to(PROJECT_ROOT)}: {len(out)} sayı")


if __name__ == "__main__":
    main()
