"""Final rapor görselleri ve tabloları (docs/rapor/figures/, docs/rapor/tables/).

Kullanım: python scripts/build_report_assets.py

Kurallar (CLAUDE.md "Rapor kuralları"):
- Yalnız results/ ve data/ okunur; hiçbir model eğitilmez, test çalıştırılmaz, results/ değiştirilmez.
- Tek istisna (kullanıcı kararı 2026-11-28): "tahmin örneği" grafiği kayıtlı checkpoint'lerle (models/*.pt)
  ÇIKARIM yapar. Eğitim yok, metrik hesaplanmaz, bu grafikten rapora sayı aktarılmaz.
- Görsellerdeki ve tablolardaki her sayı, fonksiyonun docstring'inde yazan kaynak dosyadan okunur.
- Mimari diyagramlarındaki boyutlar checkpoint metadata'sından (state_dict şekilleri, forecast sözlüğü),
  configs/*.yaml'dan ve results/lead/experiments.csv'den okunur; elle yazılmaz.
"""

import ast
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                         # ekran gerektirmeyen arka uç (sunucuda / CI'da da çalışır)
import matplotlib.dates as mdates             # noqa: E402
import matplotlib.pyplot as plt               # noqa: E402
import numpy as np                            # noqa: E402
import pandas as pd                           # noqa: E402
import torch                                  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter   # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # yalnız `src` import'u için (diğer betikler gibi);
from src.core.config import PROJECT_ROOT, load_config  # noqa: E402
from src.core.inject_anomalies import inject_anomalies, sigma_for, train_sigma_table  # noqa: E402
from src.datasets.lead.features import calendar, evaluation_labels  # noqa: E402
from src.datasets.lead.splits import building_split  # noqa: E402
from src.pipelines.anomaly_protocol import scenario_settings  # noqa: E402
from src.pipelines.train_forecast import build_model  # noqa: E402

FIG_DIR = PROJECT_ROOT / "docs" / "rapor" / "figures"
TAB_DIR = PROJECT_ROOT / "docs" / "rapor" / "tables"
RES = PROJECT_ROOT / "results"
LEAD_TABLES = RES / "lead" / "tables"
LEAD_SCORES = RES / "lead" / "scores"
SEEDS = (42, 7, 2026)                         # LEAD bölme seed'leri (configs/lead.yaml, protokol §5)

# --- Tek görsel stil ---------------------------------------------------------------------------
# Renkler rol bazlıdır: aynı rol (final model, diğer sinir ağı, klasik/ağaç, naif) her grafikte aynı renk.
# Okabe–Ito tonları; dataviz validate_palette.js ile denetlendi (mavi/yeşil/mor: PASS; yeşil–mor CVD
# farkı 7,6 → ikincil kodlama zorunlu: her rolün ayrı işaret şekli ve çizgi stili var).
ROLE_COLOR = {"final": "#0072B2", "neural": "#009E73", "classic": "#CC79A7", "naive": "#80868C"}
ROLE_MARKER = {"final": "o", "neural": "s", "classic": "D", "naive": "^"}
ROLE_LABEL = {"final": "Final model", "neural": "Diğer sinir ağı", "classic": "Klasik ML / ağaç",
              "naive": "Naif referans"}
ACTUAL = "#333333"                            # gerçek değer
ANOMALY = "#D55E00"                           # enjekte anomali vurgusu (vermilyon)
SUBTYPE_COLOR = {"gap_edge": "#E69F00", "frozen": "#56B4E9", "other": "#D55E00"}   # LEAD alt türleri
SUBTYPE_LABEL = {"gap_edge": "Boşluk kenarı", "frozen": "Donmuş okuma", "other": "Davranışsal (other)"}
PERIOD_COLOR = {"train": "#C9CDD2", "val": "#56B4E9", "val_dev": "#56B4E9", "val_hold": "#0072B2",
                "test": "#4A4F55"}
PERIOD_LABEL = {"train": "Eğitim", "val": "Doğrulama", "val_dev": "val-dev", "val_hold": "val-hold",
                "test": "Test"}
INK, MUTED, GRID = "#222222", "#5F6368", "#E6E6E6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": "#9AA0A6", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "lines.linewidth": 2.0,
})

FIGURES = []                                  # README satırları: (dosya, açıklama, kaynak, not)
TABLES = []


def tr_num(value, digits=3):
    """Sayıyı Türkçe ondalık virgülle yazar (tablolar ve etiketler için). NaN → '–'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    if value != 0 and abs(value) < 0.01:                                   # lr, weight decay, taban: 3 anlamlı basamak
        digits = int(-np.floor(np.log10(abs(value)))) + 2                   # 0,00178 · 0,0000566 (bilimsel gösterim yok)
    return f"{value:.{digits}f}".replace(".", ",")


def tr_axis(ax, axis="y", digits=None):
    """Eksen işaretlerinde ondalık virgül. digits=None: gereksiz sıfırsız kısa gösterim."""
    def fmt(v, _):
        text = f"{v:g}" if digits is None else f"{v:.{digits}f}"
        return text.replace(".", ",")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(fmt))


def save_figure(fig, name, description, source, note=""):
    """PNG'yi 300 dpi kaydeder ve README satırını kaydeder."""
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    FIGURES.append((f"{name}.png", description, source, note))
    print(f"  görsel: {name}.png")


def save_table(frame, name, title, source, note="", digits=None):
    """Tabloyu CSV (ham değerler) ve Markdown (Türkçe ondalık, başlık + kaynak notu) olarak yazar.

    digits: {sütun: ondalık basamak} — bu sütunlarda küçük değerler de sabit basamakla yazılır
    (ör. 0,00466 → 0,005), tablo içinde biçim tutarlı olsun diye. CSV'ye ham değer yazılır.
    """
    frame.to_csv(TAB_DIR / f"{name}.csv", index=False)
    digits = digits or {}
    lines = [f"**{title}**", "", "| " + " | ".join(map(str, frame.columns)) + " |",
             "|" + "---|" * len(frame.columns)]
    for _, row in frame.iterrows():
        cells = []
        for col, v in row.items():
            if not isinstance(v, (float, np.floating)):
                cells.append(str(v))
            elif col in digits and not np.isnan(v):
                cells.append(f"{v:.{digits[col]}f}".replace(".", ","))          # sabit basamak
            else:
                cells.append(tr_num(v))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"Kaynak: {source}" + (f". {note}" if note else "")]
    (TAB_DIR / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    TABLES.append((name, title, source))
    print(f"  tablo: {name}.csv / .md")


def forecast_role(group):
    """Tahmin modelinin rolü (renk/işaret): final, diğer sinir ağı, klasik/ağaç veya naif."""
    if "F13" in group:
        return "final"
    if any(k in group for k in ("Persistence", "Seasonal Naive")):
        return "naive"
    if any(k in group for k in ("Ridge", "XGBoost")):
        return "classic"
    return "neural"                           # MLP, LSTM, GRU, Seq2Seq, CNN-LSTM


HYBRID = {"L5-FE"}                            # LightGBM + GRU topluluğu: yeşil zemin + mor tarama (G18–G20, G22)


def hybrid_patch(label="Hibrit (LightGBM+GRU)"):
    """Lejant girdisi: yeşil zemin + mor tarama (G22 ile aynı)."""
    return Patch(facecolor=ROLE_COLOR["neural"], edgecolor=ROLE_COLOR["classic"], hatch="///", lw=0, label=label)


LEAD_ROLE = {"L1": "final", "L1-FE": "classic", "L1-OFF": "classic", "L2-FE": "neural", "L5-FE": "neural",
             "L4": "neural", "L4-semi": "neural", "L0-A0": "naive", "L0-R3": "naive", "IF": "classic"}
LEAD_NAME = {("L1", "behavior"): "L1 LightGBM, behavior (final)", ("L1-FE", "full"): "L1-FE LightGBM, full",
             ("L1-FE", "behavior"): "L1-FE LightGBM, behavior", ("L2-FE", "full"): "L2-FE GRU, full",
             ("L2-FE", "behavior"): "L2-FE GRU, behavior", ("L5-FE", "full"): "L5-FE LightGBM+GRU, full",
             ("L5-FE", "behavior"): "L5-FE LightGBM+GRU, behavior", ("L4", "-"): "L4 Seq2Seq artığı",
             ("L4-semi", "-"): "L4-semi Seq2Seq artığı", ("L0-A0", "-"): "L0-A0 z-skoru",
             ("L0-R3", "-"): "L0-R3 kural", ("IF", "behavior"): "Isolation Forest",
             ("L1-OFF", "full"): "L1-OFF (offline, yalnız kıyas)"}


# --- Veri yükleyiciler (yalnız okuma) ----------------------------------------------------------
def load_household():
    """data/processed/hourly.parquet ve configs/config.yaml (kronolojik dönem tarihleri)."""
    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    frame = pd.read_parquet(PROJECT_ROOT / config["paths"]["processed_file"])
    return frame, config


def period(frame, spec):
    """Config'teki {start, end} aralığını (bitiş günü 23:00 dahil) keser."""
    return frame.loc[spec["start"]:f"{spec['end']} 23:00"]


def load_checkpoint(exp_id):
    """Kayıtlı checkpoint'i yalnız okur (weights_only=True; eğitim yok)."""
    return torch.load(PROJECT_ROOT / "models" / f"{exp_id}_best.pt", map_location="cpu", weights_only=True)


def n_layers(state, prefix):
    """state_dict'teki `{prefix}.weight_ih_l{k}` sayısı = katman sayısı."""
    return len([k for k in state if k.startswith(f"{prefix}.weight_ih_l")])


# =============================================================================================
# 1. Diyagramlar (sistem akışı, mimariler, artık skoru)
# =============================================================================================
def draw_chain(ax, boxes, y=0.5, height=0.8, gap=0.05, fontsize=8.0):
    """Soldan sağa kutu zinciri çizer. boxes: [(başlık, alt satırlar, renk)]. Kutu genişliği eşit.

    Başlık kutunun üstüne, alt satırlar başlığın altına sabitlenir (çakışmasın); oklar kutular arası boşlukta.
    """
    n = len(boxes)
    width = (1 - gap * (n - 1)) / n
    top = y + height / 2
    for i, (title, sub, color) in enumerate(boxes):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, y - height / 2), width, height, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    linewidth=1.2, edgecolor=color, facecolor=color + "1F"))
        ax.text(x + width / 2, top - 0.07, title, ha="center", va="top", fontsize=fontsize + 0.8,
                fontweight="bold", color=INK)
        ax.text(x + width / 2, top - 0.27, sub, ha="center", va="top", fontsize=fontsize, color=INK,
                linespacing=1.3)
        if i < n - 1:
            ax.annotate("", xy=(x + width + gap - 0.004, y), xytext=(x + width + 0.004, y),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    ax.set_xlim(-0.01, 1.01)
    ax.figure.subplots_adjust(left=0.01, right=0.99)       # diyagramda eksen yok; kenar boşluğu gereksiz
    ax.set_ylim(0, 1)
    ax.axis("off")


def fig_system_flow():
    """Sistem akış diyagramı: üç veri seti → ön işleme → bölme → modeller → çıktılar.

    Kaynak: README.md §1 ve docs/sunum/kod_haritasi.md (modül adları). Sayı içermez.
    """
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.6))
    rows = [
        ("Hane (UCI IHEPC)", [("Ham veri", "dakikalık kW\nload.py", ACTUAL),
                              ("Ön işleme", "saatliğe indirgeme\neksik doldurma\ntakvim", MUTED),
                              ("Bölme", "kronolojik:\ntrain / val-dev /\nval-hold / test", MUTED),
                              ("Tahmin", "F13-ens\nSeq2Seq-LSTM\n+ LSTM", ROLE_COLOR["final"]),
                              ("Anomali", "A3: h=1 artığı\n÷ OOF std\n→ yumuşatma → eşik", ANOMALY),
                              ("Çıktı", "24 saatlik tahmin\nalarm blokları\ndemo", MUTED)]),
        ("Şebeke (UCI ELD)", [("Ham veri", "370 müşteri\n15 dakikalık", ACTUAL),
                              ("Ön işleme", "aktif müşteri\nseçimi, DST\ndüzeltmesi, toplam", MUTED),
                              ("Bölme", "kronolojik:\ntrain / val / test", MUTED),
                              ("Tahmin", "hane ayarları\naynen\n(yeni arama yok)", ROLE_COLOR["final"]),
                              ("Anomali", "aynı A3 tanımı\neşik ELD val'inde", ANOMALY),
                              ("Çıktı", "hane ile kıyas", MUTED)]),
        ("LEAD1.0 (gerçek etiket)", [("Ham veri", "200 bina, 2016\nsaatlik, 0/1 etiket", ACTUAL),
                                     ("Temizlik", "geçersiz satırlar\nsilinir; boşluk\ndoldurulmaz", MUTED),
                                     ("Bina bölmesi", "3 seed ×\ntrain / val / test", MUTED),
                                     ("Öznitelikler", "nedensel:\nyalnız geçmiş,\nmutlak tarih yok", MUTED),
                                     ("Sınıflandırıcı", "L1 LightGBM (final)\nkıyas: L2 GRU,\nL4 Seq2Seq artığı", ROLE_COLOR["final"]),
                                     ("Çıktı", "alt tür bazında\nPR-AUC,\nROC-AUC", MUTED)]),
    ]
    for ax, (title, boxes) in zip(axes, rows):
        draw_chain(ax, boxes)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=2)
    fig.suptitle("Sistem akışı: üç veri seti, ortak yöntem hattı", x=0.01, ha="left", fontsize=12)
    save_figure(fig, "G01_sistem_akisi", "Üç veri setinin ön işleme → bölme → model → çıktı akışı.",
                "README.md §1; docs/sunum/kod_haritasi.md")


def fig_seq2seq():
    """Seq2Seq-LSTM (F10-opt) mimarisi, tensör boyutlarıyla.

    Boyutlar models/F10-opt_best.pt'den: lookback/horizon = forecast sözlüğü; F = len(features);
    gizli boyut = encoder.weight_hh_l0.shape[1]; decoder girdisi = decoder.weight_ih_l0.shape[1];
    katman = encoder.weight_ih_l* sayısı. Kod: src/models/seq2seq.py (forward).
    """
    ck = load_checkpoint("F10-opt")
    st, fc = ck["state_dict"], ck["forecast"]
    L, Hz, F = fc["lookback"], fc["horizon"], len(ck["features"])
    H, D, K = st["encoder.weight_hh_l0"].shape[1], st["decoder.weight_ih_l0"].shape[1], n_layers(st, "encoder")
    boxes = [("Girdi (geçmiş)", f"X: [B, {L}, {F}]\ntüketim + {F - 1} takvim\nölçek: yalnız train", ACTUAL),
             ("Encoder LSTM", f"{K} katman, H = {H}\ngeçmişi özetler", ROLE_COLOR["final"]),
             ("Durum (h, c)", f"[{K}, B, {H}]\n× 2", MUTED),
             ("Decoder LSTM", f"girdi: [B, {Hz}, {D}]\nhedef saatlerin\ntakvimi (gerçek\nhedef YOK)",
              ROLE_COLOR["final"]),
             ("Linear", f"{H} → 1\nher hedef saat için", MUTED),
             ("Çıktı", f"ŷ: [B, {Hz}] kW\n(ters ölçekleme)", ACTUAL)]
    fig, ax = plt.subplots(figsize=(11, 2.6))
    draw_chain(ax, boxes)
    ax.set_title(f"Seq2Seq-LSTM (F10-opt): {L} saat geçmiş → {Hz} saat tahmin; teacher forcing yok, "
                 "önceki tahmin decoder'a verilmez", loc="left", fontsize=10.5)
    save_figure(fig, "G02_mimari_seq2seq", "Seq2Seq-LSTM (F10-opt) kodlayıcı–çözücü mimarisi ve tensör boyutları.",
                "models/F10-opt_best.pt (forecast, state_dict şekilleri); src/models/seq2seq.py")


def fig_lstm():
    """LSTM (F5-opt) mimarisi. Boyutlar models/F5-opt_best.pt'den; kod src/models/lstm.py."""
    ck = load_checkpoint("F5-opt")
    st, fc = ck["state_dict"], ck["forecast"]
    L, Hz, F = fc["lookback"], fc["horizon"], len(ck["features"])
    H, K = st["lstm.weight_hh_l0"].shape[1], n_layers(st, "lstm")
    out_in, out_n = st["output.weight"].shape[1], st["output.weight"].shape[0]
    boxes = [("Girdi", f"X: [B, {L}, {F}]", ACTUAL),
             ("LSTM", f"{K} katman, H = {H}\nkatmanlar arası dropout\n{tr_num(fc['dropout'], 2)}",
              ROLE_COLOR["neural"]),
             ("Son gizli durum", f"h_T: [B, {H}]", MUTED),
             ("Linear", f"{out_in} → {out_n}\n(doğrudan çok çıktılı)", MUTED),
             ("Çıktı", f"ŷ: [B, {Hz}] kW", ACTUAL)]
    fig, ax = plt.subplots(figsize=(10, 2.4))
    draw_chain(ax, boxes)
    ax.set_title(f"LSTM (F5-opt): {Hz} saat tek seferde (MIMO); kayıp = {fc['loss']}", loc="left", fontsize=10.5)
    save_figure(fig, "G03_mimari_lstm", "LSTM (F5-opt) mimarisi ve tensör boyutları.",
                "models/F5-opt_best.pt; src/models/lstm.py")


def lead_l2_params():
    """LEAD L2 (GRU) ayarları seed başına: results/lead/experiments.csv (model == 'L2', set == 'full')."""
    exp = pd.read_csv(RES / "lead" / "experiments.csv")
    rows = exp[(exp["model"] == "L2") & (exp["set"] == "full") & (exp["bolme"] == "bina")]
    return {int(r.seed): json.loads(r.params) for r in rows.itertuples()}


def lead_weight_decay():
    """LEAD GRU'nun Adam weight decay değeri: config'te değil, train_classifier içinde sabit yazılıdır.

    Değer elle kopyalanmasın diye kaynak koddan okunur (src/pipelines/lead_models.py, `weight_decay=...`).
    """
    code = (PROJECT_ROOT / "src" / "pipelines" / "lead_models.py").read_text(encoding="utf-8")
    body = code.split("def train_classifier", 1)[1].split("\ndef ", 1)[0]
    return float(re.search(r"weight_decay=([0-9.eE-]+)", body).group(1))


def fig_gru():
    """GRU mimarileri: hane F6-C (tahmin) ve LEAD L2 (eksiklik maskeli sınıflandırıcı).

    Hane: models/F6-C_best.pt (state_dict şekilleri). LEAD: kanal sayısı koddan — sequence_array
    (src/pipelines/lead_models.py: log okuma + [full'de maske] + takvim) + add_relative_channel (+1);
    takvim sütun sayısı src/datasets/lead/features.calendar çıktısından; pencere configs/lead.yaml deep.window;
    gizli boyut/katman results/lead/experiments.csv (seed başına).
    """
    ck = load_checkpoint("F6-C")
    st, fc = ck["state_dict"], ck["forecast"]
    L, Hz, F = fc["lookback"], fc["horizon"], len(ck["features"])
    H, K = st["gru.weight_hh_l0"].shape[1], n_layers(st, "gru")
    lead_cfg = load_config(PROJECT_ROOT / "configs" / "lead.yaml")
    W = lead_cfg["deep"]["window"]
    n_cal = calendar(pd.date_range("2016-01-01", periods=2, freq="h")).shape[1]
    C_full = 1 + 1 + n_cal                     # log okuma + eksiklik maskesi + takvim
    params = lead_l2_params()
    hs = "\n".join(f"seed {s}: {p['hidden']} × {p['layers']}" for s, p in sorted(params.items()))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6))
    draw_chain(axes[0], [("Girdi", f"X: [B, {L}, {F}]\nC seti: B + alt\nsayaçlar, voltaj,\nreaktif güç", ACTUAL),
                         ("GRU", f"{K} katman, H = {H}", ROLE_COLOR["neural"]),
                         ("Son gizli durum", f"[B, {H}]", MUTED),
                         ("Linear", f"{H} → {Hz}", MUTED),
                         ("Çıktı", f"ŷ: [B, {Hz}] kW", ACTUAL)])
    axes[0].set_title(f"(a) Hane GRU (F6-C): {L} saat → {Hz} saat tahmin", loc="left", fontsize=10.5)
    draw_chain(axes[1], [("Girdi (full seti)", f"X: [B, {W}, {C_full}]\nlog okuma (ileri\ndolgu) + eksiklik\nmaskesi + {n_cal} takvim", ACTUAL),
                         ("Göreli kanal", f"okuma − pencere\nmedyanı eklenir\n→ [B, {W}, {C_full + 1}]", MUTED),
                         ("GRU", f"H × katman (Optuna)\n{hs}", ROLE_COLOR["neural"]),
                         ("Son durum", "[B, H]\n+ Dropout", MUTED),
                         ("Linear → σ", "logit [B] → olasılık\nağırlıklı BCE", ACTUAL)])
    axes[1].set_title(f"(b) LEAD L2 GRU sınıflandırıcı, full seti (kutulardaki boyutlar): son {W} saat → t saatinin "
                      f"anomali olasılığı\n    behavior setinde eksiklik maskesi yok: girdi [B, {W}, {C_full - 1}], "
                      f"göreli kanalla [B, {W}, {C_full}]", loc="left", fontsize=10.5)
    save_figure(fig, "G04_mimari_gru", "Hane GRU (F6-C) ve LEAD L2 GRU (eksiklik maskeli) mimarileri.",
                "models/F6-C_best.pt; src/pipelines/lead_models.py (sequence_array); "
                "src/models/lead_classifiers.py; configs/lead.yaml; results/lead/experiments.csv")


def fig_autoencoder():
    """LSTM-Autoencoder (A2). Boyutlar models/A2_best.pt state_dict'inden; pencere configs/config.yaml
    anomaly.ae.window; kod src/models/autoencoder.py (forward: gizil vektör her adıma kopyalanır)."""
    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    st = load_checkpoint("A2")["state_dict"]
    W = config["anomaly"]["ae"]["window"]
    F = st["encoder_1.weight_ih_l0"].shape[1]
    h1, z = st["encoder_1.weight_hh_l0"].shape[1], st["encoder_2.weight_hh_l0"].shape[1]
    boxes = [("Girdi", f"X: [B, {W}, {F}]\nyalnız tüketim", ACTUAL),
             ("Encoder 1", f"LSTM {F} → {h1}\n[B, {W}, {h1}]", ROLE_COLOR["neural"]),
             ("Encoder 2", f"LSTM {h1} → {z}\nson durum\nz: [B, {z}]", ROLE_COLOR["neural"]),
             ("Tekrarla", f"z her adıma\n[B, {W}, {z}]", MUTED),
             ("Decoder ×2", f"LSTM {z} → {z} → {h1}\n[B, {W}, {h1}]", ROLE_COLOR["neural"]),
             ("Linear + hata", f"{h1} → {F}\nX̂: [B, {W}, {F}]\nskor = (X − X̂)²", ANOMALY)]
    fig, ax = plt.subplots(figsize=(11, 2.6))
    draw_chain(ax, boxes)
    ax.set_title(f"LSTM-Autoencoder (A2): {W} saatlik pencere, darboğaz {z}; yalnız train'de eğitilir.\n"
                 "Saat skoru = o saati içeren pencerelerin hatalarının ortalaması; pencere sonraki saatleri de "
                 "içerdiği için çevrimdışıdır", loc="left", fontsize=10.5)
    save_figure(fig, "G05_mimari_lstm_ae", "LSTM-Autoencoder (A2) mimarisi ve yeniden yapılandırma skoru.",
                "models/A2_best.pt; configs/config.yaml (anomaly.ae); src/models/autoencoder.py")


def fig_residual_flow():
    """Artık tabanlı skor akışı (A3-s2s-norm). Eşik ve pencere results/tables/anomaly_protocol_selection.csv'den
    (val-dev seçimi); tanım src/models/residual_detector.py, docs/final_test_protokolu.md §2."""
    sel = pd.read_csv(RES / "tables" / "anomaly_protocol_selection.csv")
    row = sel[sel["method"] == "A3-s2s-norm"].iloc[0]
    w, thr = int(row["smooth"]), float(row["threshold"])
    boxes = [("1 saat ileri", "F10-opt: ŷ(t)\nyalnız t−1'e\nkadar veri", ROLE_COLOR["final"]),
             ("Artık", "|y(t) − ŷ(t)|  (kW)", MUTED),
             ("Normalizasyon", "÷ std(saat × gün)\nOOF artıklarından\n(train son 12 ay)", MUTED),
             ("Yumuşatma", f"geriye dönük\nortalama, w = {w}", MUTED),
             ("Eşik", f"skor ≥ {tr_num(thr)}\n(val-dev olay F1 ile)", ANOMALY),
             ("Alarm blokları", "ardışık alarm\nsaatleri = tek blok", ANOMALY)]
    fig, ax = plt.subplots(figsize=(11, 2.5))
    draw_chain(ax, boxes)
    ax.set_title("A3-s2s-norm: tahmin → artık → normalizasyon → eşik (hiçbir adım geleceğe bakmaz)",
                 loc="left", fontsize=10.5)
    save_figure(fig, "G06_artik_skoru_akisi", "Final hane anomali yönteminin (A3-s2s-norm) skor akışı.",
                "results/tables/anomaly_protocol_selection.csv; src/models/residual_detector.py")


# =============================================================================================
# 2. Veri setleri: örüntü, örnek seriler, bölmeler
# =============================================================================================
def fig_household_pattern(frame, config):
    """Hane günlük/haftalık örüntü: saat × gün ortalama kW ısı haritası ve hafta içi/sonu profili.

    Yalnız TRAIN dönemi ve doldurulmamış saatler (EDA kuralı, deney_gunlugu 2026-10-29).
    Kaynak: data/processed/hourly.parquet; dönem configs/config.yaml split.train.
    """
    train = period(frame, config["split"]["train"])
    train = train[train["is_imputed"] == 0]
    y = train["Global_active_power"]
    grid = y.groupby([y.index.day_of_week, y.index.hour]).mean().unstack()      # [7 gün, 24 saat]
    days = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.45})
    im = axes[0].imshow(grid.to_numpy(), aspect="auto", cmap="Blues", origin="upper")
    axes[0].set_yticks(range(7), days)
    axes[0].set_xticks(range(0, 24, 3), [f"{h:02d}" for h in range(0, 24, 3)])
    axes[0].set_xlabel("Günün saati")
    axes[0].grid(False)
    cb = fig.colorbar(im, ax=axes[0], fraction=0.04)
    cb.set_label("kW")
    tr_axis(cb.ax, "y")
    axes[0].set_title("(a) Saat × haftanın günü, ortalama (train)", loc="left")
    weekend = y.index.day_of_week >= 5
    for mask, label, color, ls in ((~weekend, "Hafta içi", ROLE_COLOR["final"], "-"),
                                   (weekend, "Hafta sonu", ROLE_COLOR["classic"], "--")):
        prof = y[mask].groupby(y[mask].index.hour).mean()
        axes[1].plot(prof.index, prof.to_numpy(), color=color, ls=ls, label=label)
    axes[1].set_xlabel("Günün saati")
    axes[1].set_ylabel("Ortalama tüketim (kW)")
    axes[1].set_xticks(range(0, 24, 3), [f"{h:02d}" for h in range(0, 24, 3)])
    tr_axis(axes[1])
    axes[1].legend(loc="upper left")
    axes[1].set_title("(b) Günlük profil (train)", loc="left")
    save_figure(fig, "G07_hane_oruntu", "Hane tüketiminin günlük ve haftalık örüntüsü (yalnız eğitim dönemi).",
                "data/processed/hourly.parquet; configs/config.yaml (split.train)")


def fig_sample_series(frame, config):
    """Her veri setinden bir örnek seri.

    Hane ve ELD: eğitim döneminden sabit kurala göre seçilmiş bir hafta (Kasım'ın ilk tam haftası; ELD için
    eğitimin son yılı). LEAD: medyan tüketimi bütün binaların medyanına en yakın bina, bütün yıl; etiketli
    saatler alt türüne göre renkli. Kaynak: data/processed/{hourly,eld_hourly,lead_clean}.parquet,
    results/lead/tables/building_summary.csv (median_reading_kwh), configs/lead.yaml (frozen_min_run).
    """
    eld_cfg = load_config(PROJECT_ROOT / "configs" / "eld.yaml")
    eld = pd.read_parquet(PROJECT_ROOT / eld_cfg["paths"]["processed_file"])
    target_eld = [c for c in eld.columns if "load" in c][0]
    lead_cfg = load_config(PROJECT_ROOT / "configs" / "lead.yaml")
    clean = pd.read_parquet(PROJECT_ROOT / lead_cfg["paths"]["processed_file"]).sort_values(
        ["building_id", "timestamp"]).reset_index(drop=True)
    summary = pd.read_csv(LEAD_TABLES / "building_summary.csv")
    med = summary["median_reading_kwh"]
    building = int(summary.loc[(med - med.median()).abs().idxmin(), "building_id"])
    labels = evaluation_labels(clean, lead_cfg["evaluation"]["frozen_min_run"])

    def first_full_november_week(index, year):
        start = pd.Timestamp(f"{year}-11-01")
        start += pd.Timedelta(days=(7 - start.day_of_week) % 7)              # ilk Pazartesi
        return start, start + pd.Timedelta(hours=7 * 24 - 1)

    fig, axes = plt.subplots(3, 1, figsize=(11, 7.6))
    hane_year = pd.Timestamp(config["split"]["train"]["end"]).year - 1
    s, e = first_full_november_week(frame.index, hane_year)
    w = frame.loc[s:e, "Global_active_power"]
    axes[0].plot(w.index, w.to_numpy(), color=ACTUAL, lw=1.4)
    axes[0].set_ylabel("Tüketim (kW)")
    axes[0].set_title(f"(a) Hane: {s:%d.%m.%Y} haftası (train), saatlik", loc="left")
    eld_year = pd.Timestamp(eld_cfg["split"]["train"]["end"]).year
    s, e = first_full_november_week(eld.index, eld_year)
    w = eld.loc[s:e, target_eld] / 1000                                     # kW → MW (yalnız gösterim)
    axes[1].plot(w.index, w.to_numpy(), color=ACTUAL, lw=1.4)
    axes[1].set_ylabel("Toplam yük (MW)")
    axes[1].set_title(f"(b) Şebeke (ELD, 160 müşteri toplamı): {s:%d.%m.%Y} haftası (train)", loc="left")
    b = clean["building_id"] == building
    sub = clean[b]
    axes[2].plot(sub["timestamp"], sub["meter_reading"], color="#9AA0A6", lw=0.6)
    for kind in ("gap_edge", "frozen", "other"):
        m = b & (labels["subtype"] == kind)
        axes[2].scatter(clean.loc[m, "timestamp"], clean.loc[m, "meter_reading"], s=9, color=SUBTYPE_COLOR[kind],
                        label=SUBTYPE_LABEL[kind], zorder=3, edgecolors="white", linewidths=0.3)
    axes[2].set_ylabel("Okuma (kWh)")
    axes[2].set_title(f"(c) LEAD: bina {building} (medyan tüketime en yakın bina), 2016; etiketli saatler "
                      "alt türe göre", loc="left")
    axes[2].legend(loc="upper left", ncol=3, markerscale=1.6, fontsize=8.5)   # Ocak–Mayıs üstü boş
    for ax, fmt in zip(axes, ("%d.%m", "%d.%m", "%m.%Y")):
        tr_axis(ax)
        ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))      # gün.ay; LEAD'de ay.yıl
    fig.tight_layout()
    save_figure(fig, "G08_ornek_seriler", "Üç veri setinden birer örnek seri (hane, şebeke, LEAD).",
                "data/processed/hourly.parquet, eld_hourly.parquet, lead_clean.parquet; "
                "results/lead/tables/building_summary.csv")


def fig_split_timeline(config):
    """Bölme zaman çizelgesi: hane (train / val-dev / val-hold / test) ve ELD (train / val / test).

    Tarihler configs/config.yaml (split, val_dev, val_hold) ve configs/eld.yaml (split).
    """
    eld = load_config(PROJECT_ROOT / "configs" / "eld.yaml")["split"]
    sp = config["split"]
    rows = [("Hane", [("train", sp["train"]), ("val_dev", sp["val_dev"]), ("val_hold", sp["val_hold"]),
                      ("test", sp["test"])]),
            ("Şebeke (ELD)", [("train", eld["train"]), ("val", eld["val"]), ("test", eld["test"])])]
    fig, axes = plt.subplots(2, 1, figsize=(11, 3.6))
    for ax, (name, parts) in zip(axes, rows):
        for key, spec in parts:
            s, e = pd.Timestamp(spec["start"]), pd.Timestamp(spec["end"]) + pd.Timedelta(days=1)
            ax.barh(0, (e - s).days, left=s, height=0.75, color=PERIOD_COLOR[key], edgecolor="white", linewidth=2)
            color = "white" if key in ("val_hold", "test") else INK
            dates = f"{s:%m.%Y}–{e - pd.Timedelta(days=1):%m.%Y}"
            if (e - s).days > 150:                                          # geniş dilim: tarih kutunun içinde
                ax.text(s + (e - s) / 2, 0, f"{PERIOD_LABEL[key]}\n{dates}", ha="center", va="center",
                        fontsize=8.3, color=color)
            else:                                                           # dar dilim: tarih iki satır, küçük
                two_lines = dates.replace("–", "–\n")
                ax.text(s + (e - s) / 2, 0, f"{PERIOD_LABEL[key]}\n{two_lines}", ha="center",
                        va="center", fontsize=7.2, color=color)
        ax.set_yticks([])
        ax.set_title(name, loc="left")
        ax.grid(False)
        ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("Tarih")
    fig.suptitle("Kronolojik bölme (rastgele karıştırma yok; test her veri setinde bir kez)", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, "G09_bolme_zaman_cizelgesi", "Hane ve şebeke verisinin kronolojik bölme çizelgesi.",
                "configs/config.yaml (split, val_dev, val_hold); configs/eld.yaml (split)")


def fig_lead_split():
    """LEAD bina bölmesi şeması: 3 seed × 200 bina, her hücre binanın parçası.

    Kaynak: results/lead/tables/splits.csv (bolme == 'bina').
    """
    sp = pd.read_csv(LEAD_TABLES / "splits.csv")
    sp = sp[sp["bolme"] == "bina"]
    buildings = np.sort(sp["building_id"].unique())
    code = {"train": 0, "val": 1, "test": 2}
    grid = np.full((len(SEEDS), len(buildings)), np.nan)
    for i, seed in enumerate(SEEDS):
        part = sp[sp["seed"] == seed].set_index("building_id")["parca"]
        grid[i] = [code[part[b]] for b in buildings]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([PERIOD_COLOR["train"], PERIOD_COLOR["val"], PERIOD_COLOR["test"]])
    fig, ax = plt.subplots(figsize=(11, 2.0))
    ax.imshow(grid, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=2)
    counts = sp[sp["seed"] == SEEDS[0]]["parca"].value_counts()
    ax.set_yticks(range(len(SEEDS)), [f"seed {s}" for s in SEEDS])
    ax.set_xlabel(f"Bina (kimliğe göre sıralı, {len(buildings)} bina)")
    ax.set_xticks([])
    ax.grid(False)
    ax.legend(handles=[Patch(color=PERIOD_COLOR[k], label=f"{PERIOD_LABEL[k]} ({counts[k]} bina)")
                       for k in ("train", "val", "test")], loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title("LEAD bina bölmesi: aynı bina iki parçada bulunmaz; her seed ayrı bölme", loc="left")
    save_figure(fig, "G10_lead_bina_bolmesi", "LEAD'in bina bazlı bölmesi (3 seed).",
                "results/lead/tables/splits.csv")


# =============================================================================================
# 3. Tahmin
# =============================================================================================
def load_forecaster(exp_id):
    """Kayıtlı checkpoint'ten modeli kurar (eğitim yok). Mimari ve ölçek istatistikleri metadata'dan."""
    ck = load_checkpoint(exp_id)
    features = ck["features"]
    future = len(features) - 1 if ck["model_name"] == "seq2seq" else 0     # decoder: hedef saatlerin takvimi
    model = build_model(ck["model_name"], len(features), ck["forecast"], future)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, ck


def day_ahead(frame, day, model, ck):
    """Bir gün için gün öncesi 24 saatlik tahmin (kW). Girdi yalnız günün öncesindeki `lookback` saat.

    X [1, L, F] = (ham − feature_mean) / feature_scale (ölçek checkpoint'te, yalnız train'den);
    seq2seq decoder girdisi [1, 24, F−1] = hedef saatlerin takvimi (önceden bilinir). Çıktı ters ölçeklenir.
    """
    L, Hz = ck["forecast"]["lookback"], ck["forecast"]["horizon"]
    hist = pd.date_range(day - pd.Timedelta(hours=L), periods=L, freq="h")
    target = pd.date_range(day, periods=Hz, freq="h")
    feats = ck["features"]
    x = (frame.loc[hist, feats].to_numpy(np.float64) - np.asarray(ck["feature_mean"])) / np.asarray(
        ck["feature_scale"])
    x = torch.from_numpy(x.astype(np.float32))[None]
    with torch.inference_mode():
        if ck["model_name"] == "seq2seq":
            fut = torch.from_numpy(frame.loc[target, feats[1:]].to_numpy(np.float32))[None]
            scaled = model(x, fut)
        else:
            scaled = model(x)
    return scaled.numpy().reshape(-1) * ck["target_scale"][0] + ck["target_mean"][0]


def fig_forecast_week(frame, config):
    """Tahmin örneği: test döneminde 7 ardışık gün öncesi tahmin (gerçek, F13-ens, SN168).

    Kayıtlı tahmin dizisi yok (results/predictions/ git ve Release dışında) → kayıtlı checkpoint'lerle çıkarım
    (models/F10-opt_best.pt, models/F5-opt_best.pt). Topluluk ağırlıkları results/tables/F13-ens_weight_grid_val.csv
    (val MAE'si en düşük satır). Hafta seçimi sabit kural: testteki ilk Pazartesi'den başlayan, 7 günün hepsinde
    geçmiş 48 saat ve hedef 24 saatin doldurulmamış olduğu ilk hafta (sonuca göre seçilmez).
    METRİK HESAPLANMAZ; bu grafikten rapora sayı aktarılmaz.
    """
    grid = pd.read_csv(RES / "tables" / "F13-ens_weight_grid_val.csv").sort_values("MAE").iloc[0]
    members, weights = ast.literal_eval(grid["members"]), ast.literal_eval(grid["weights"])
    used = {m: w for m, w in zip(members, weights) if w > 0}               # ağırlığı 0 olan üye (XGBoost) yok
    models = {m: load_forecaster(m) for m in used}
    L = max(ck["forecast"]["lookback"] for _, ck in models.values())
    test = period(frame, config["split"]["test"])
    imputed = frame["is_imputed"]

    def valid(day):
        hours = pd.date_range(day - pd.Timedelta(hours=L), periods=L + 24, freq="h")
        return hours.isin(frame.index).all() and imputed.reindex(hours).eq(0).all()

    day = test.index[0].normalize()
    day += pd.Timedelta(days=(7 - day.day_of_week) % 7)
    while not all(valid(day + pd.Timedelta(days=k)) for k in range(7)):
        day += pd.Timedelta(days=7)
    times, actual, ens, sn = [], [], [], []
    for k in range(7):
        d = day + pd.Timedelta(days=k)
        target = pd.date_range(d, periods=24, freq="h")
        pred = sum(w * day_ahead(frame, d, *models[m]) for m, w in used.items())
        times.extend(target)
        actual.extend(frame.loc[target, "Global_active_power"])
        ens.extend(pred)
        sn.extend(frame.loc[target - pd.Timedelta(hours=168), "Global_active_power"])   # SN168: 1 hafta önce
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(times, actual, color=ACTUAL, lw=1.6, label="Gerçek tüketim")
    ax.plot(times, ens, color=ROLE_COLOR["final"], lw=2.0, label="F13-ens (final)")
    ax.plot(times, sn, color=ROLE_COLOR["naive"], lw=1.4, ls="--", label="Seasonal Naive 168")
    for k in range(1, 7):
        ax.axvline(day + pd.Timedelta(days=k), color=GRID, lw=1, zorder=0)
    ax.set_ylabel("Tüketim (kW)")
    ax.set_xlabel("Tarih (her gün 00:00'da 24 saatlik yeni tahmin)")
    tr_axis(ax)
    ax.legend(loc="upper left", ncol=3)
    ax.set_title(f"Hane, test: {day:%d.%m.%Y} haftası, gün öncesi tahminler (48 saat geçmiş → 24 saat)",
                 loc="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    save_figure(fig, "G11_tahmin_ornegi_hafta", "Test döneminden bir haftada gerçek tüketim, F13-ens ve SN168.",
                "models/F10-opt_best.pt, models/F5-opt_best.pt (çıkarım); results/tables/F13-ens_weight_grid_val.csv; "
                "data/processed/hourly.parquet",
                "Kayıtlı tahmin dizisi olmadığı için yalnız kayıtlı checkpoint'lerle tahmin üretildi; model "
                "eğitilmedi, metrik hesaplanmadı, bu grafikten rapora sayı aktarılmaz (kullanıcı kararı 2026-11-28). "
                "Hafta sabit kuralla seçildi (testin ilk tam, doldurulmamış haftası), sonuca göre değil.")


def fig_forecast_comparison():
    """Tahmin modelleri: test MAE (3 seed'li modellerde ± std hata çubuğu) ve val MAE. Sıra test MAE.

    Kaynak: results/tables/final_forecast_val_vs_test.csv.
    """
    t = pd.read_csv(RES / "tables" / "final_forecast_val_vs_test.csv").sort_values("test_MAE_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(t))
    for i, r in enumerate(t.itertuples()):
        role = forecast_role(r.group)
        ax.barh(i, r.test_MAE_mean, height=0.55, color=ROLE_COLOR[role], alpha=0.9,
                xerr=r.test_MAE_std if r.n_seeds > 1 else None, error_kw=dict(ecolor=INK, capsize=3, lw=1.2))
        ax.plot(r.val_MAE_mean, i, marker="|", ms=14, mew=2, color=INK)
    ax.set_yticks(y, [g.replace(" (final)", "\n(final)") for g in t["group"]])
    ax.set_xlabel("MAE (kW, 24 saat ufuk ortalaması); düşük daha iyi")
    tr_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    handles = [Patch(color=ROLE_COLOR[k], label=ROLE_LABEL[k]) for k in ("final", "neural", "classic", "naive")]
    handles.append(plt.Line2D([], [], marker="|", ms=12, mew=2, color=INK, ls="", label="Val MAE"))
    ax.legend(handles=handles, loc="upper right")
    ax.set_title("Hane tahmin modelleri: test MAE (çubuk, 3 seed'lilerde ± std) ve val MAE (çizgi)", loc="left")
    save_figure(fig, "G12_tahmin_model_karsilastirma", "Bütün tahmin modellerinin val ve test MAE'si.",
                "results/tables/final_forecast_val_vs_test.csv")


def fig_horizon():
    """Ufka göre MAE (h = 1…24), hane ve ELD; F13-ens (3 seed ortalaması), XGBoost ve SN168.

    Kaynak: results/tables/forecast_test_horizon.csv, results/eld/tables/forecast_test_horizon.csv.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    specs = [("Hane", RES / "tables" / "forecast_test_horizon.csv", 1.0, "kW",
              {"F13-ens (final)": "final", "F12-L336 XGBoost": "classic", "F2 Seasonal Naive 168": "naive"}),
             ("Şebeke (ELD)", RES / "eld" / "tables" / "forecast_test_horizon.csv", 1000.0, "MW",
              {"F13-ens (final)": "final", "F12-L336 XGBoost": "classic", "F2 Seasonal Naive 168": "naive"})]
    for ax, (name, path, div, unit, models) in zip(axes, specs):
        h = pd.read_csv(path)
        for model, role in models.items():
            part = h[h["model"] == model].groupby("horizon")["MAE"].mean() / div   # seed'ler arası ortalama
            ax.plot(part.index, part.to_numpy(), color=ROLE_COLOR[role], marker=ROLE_MARKER[role], ms=4,
                    ls="--" if role == "naive" else "-", label=model)
        ax.set_xlabel("Tahmin ufku h (saat)")
        ax.set_ylabel(f"MAE ({unit})")
        tr_axis(ax)
        ax.set_title(f"{name}, test", loc="left")
    axes[0].legend(loc="lower right")
    save_figure(fig, "G13_ufka_gore_mae", "Hane ve şebekede ufka göre test MAE'si.",
                "results/tables/forecast_test_horizon.csv; results/eld/tables/forecast_test_horizon.csv",
                "3 seed'li modellerde eğri seed ortalamasıdır.")


# =============================================================================================
# 4. Anomali (hane)
# =============================================================================================
def fig_synthetic_types(frame, config):
    """Sentetik anomali türleri: val-dev'in KOPYASINA ana senaryo ayarlarıyla, her tür ayrı enjekte edilir.

    Ayarlar: src/pipelines/anomaly_protocol.scenario_settings(config, "main"); σ yalnız train'den
    (train_sigma_table). Seed = configs/config.yaml protocol.scenarios.main.seeds.val_dev[0].
    Orijinal tablo değişmez (inject_anomalies kopya döndürür). Her türün ilk olayı ±3 günlük pencerede.
    """
    target = config["preprocess"]["target"]
    settings = scenario_settings(config, "main")
    train = period(frame, config["split"]["train"])
    dev = period(frame, config["split"]["val_dev"])
    sigma = sigma_for(dev, train_sigma_table(train, target))
    seed = config["protocol"]["scenarios"]["main"]["seeds"]["val_dev"][0]
    names = {"spike": "Ani yükselme (spike)", "drop": "Düşüş / kesinti (drop)",
             "level_shift": "Seviye kayması", "pattern": "Gece desen anomalisi"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharey=False)
    for ax, (kind, title) in zip(axes.ravel(), names.items()):
        injected, labels = inject_anomalies(dev, target, settings, seed, sigma, anomaly_types=[kind])
        hit = labels.index[labels["anomaly_type"] == kind]
        center = hit[0]
        s, e = center - pd.Timedelta(days=3), center + pd.Timedelta(days=3)
        ax.plot(dev.loc[s:e].index, dev.loc[s:e, target], color="#9AA0A6", lw=1.3, label="Orijinal")
        ax.plot(injected.loc[s:e].index, injected.loc[s:e, target], color=ROLE_COLOR["final"], lw=1.3,
                label="Enjekte kopya")
        shown = hit[(hit >= s) & (hit <= e)]
        run_id = (shown.to_series().diff() != pd.Timedelta(hours=1)).cumsum()   # ardışık etiketli saatler = 1 olay
        for k, (_, run) in enumerate(shown.to_series().groupby(run_id.to_numpy())):
            ax.axvspan(run.iloc[0], run.iloc[-1] + pd.Timedelta(hours=1), color=ANOMALY, alpha=0.2, lw=0,
                       label="Etiketli saatler" if k == 0 else None)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Tüketim (kW)")
        tr_axis(ax)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Sentetik anomali türleri (ana senaryo, val-dev kopyası, seed {seed})", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, "G14_sentetik_anomali_turleri", "Dört sentetik anomali türünün orijinal seri üzerinde örneği.",
                "src/core/inject_anomalies.py; configs/config.yaml (protocol.scenarios.main); "
                "data/processed/hourly.parquet",
                "Enjeksiyon kopyada yapılır; orijinal veri değişmez. Grafik yalnız gösterimdir, metrik içermez.")


METHOD_NAME = {"A0": "z-skoru", "A1": "Isolation Forest", "A2": "LSTM-AE", "A3-s2s-norm": "Seq2Seq artığı (final)",
               "A3-ens-norm": "topluluk artığı", "A3-s2s-hmean": "çok ufuklu artık", "A5-mean-z": "z-skoru + artık"}
# Kısa adlar results/tables/anomaly_protocol_test.csv 'label' sütunundaki tanımların özetidir.


def fig_anomaly_periods():
    """Hane anomali: yöntem başına olay F1, val-dev / val-hold / test (ana ve zor senaryo).

    Kaynak: results/tables/final_anomaly_val_vs_test.csv (val 10 seed, test 5 seed ortalaması).
    """
    t = pd.read_csv(RES / "tables" / "final_anomaly_val_vs_test.csv")
    order = ["A0", "A1", "A2", "A3-s2s-norm", "A3-ens-norm", "A3-s2s-hmean", "A5-mean-z"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, scen, title in zip(axes, ("main", "hard"), ("Ana senaryo", "Zor senaryo")):
        part = t[t["scenario"] == scen]
        for j, sp in enumerate(("val_dev", "val_hold", "test")):
            x = part[part["split"] == sp].set_index("method").reindex(order)
            ax.plot(x["event_f1_mean"], np.arange(len(order)) + (j - 1) * 0.22, ls="", marker="o", ms=7,
                    color=PERIOD_COLOR[sp], label=PERIOD_LABEL[sp], markeredgecolor="white")
        ax.set_yticks(range(len(order)), [f"{m} {METHOD_NAME[m]}" for m in order])
        ax.set_xlabel("Olay F1 (seed ortalaması)")
        ax.set_xlim(0, 1)
        ax.axvline(0.70, color=ANOMALY, ls=":", lw=1.2)
        ax.text(0.71, -0.55, "H3 hedefi 0,70\n(karşılanmadı)", fontsize=8, color=ANOMALY, va="top")   # üstte (eksen ters)
        tr_axis(ax, "x")
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right")
    fig.suptitle("Hane anomali tespiti: yöntem başına olay F1, üç dönemde (val-dev ve val-hold 10 seed, test 5 seed)",
                 x=0.01, ha="left", y=1.02)
    save_figure(fig, "G15_hane_anomali_donemler", "Hane anomali yöntemlerinin üç dönemde olay F1'i.",
                "results/tables/final_anomaly_val_vs_test.csv",
                "Hedef çizgisi 0,70 öneri formundaki H3 hedefidir (sonuç değil).")


def fig_hane_vs_sebeke():
    """Hane ve şebeke: F13-ens 24 saat MAPE* ve R², anomali olay F1 ve PR-AUC (test). İki ayrı ölçek → ayrı
    paneller (çift eksen yok). Kaynak: results/eld/tables/hane_vs_sebeke_forecast.csv (level b_24h),
    hane_vs_sebeke_anomaly.csv."""
    f = pd.read_csv(RES / "eld" / "tables" / "hane_vs_sebeke_forecast.csv")
    f = f[(f["level"] == "b_24h") & (f["group"] == "F13-ens (final)")].iloc[0]
    a = pd.read_csv(RES / "eld" / "tables" / "hane_vs_sebeke_anomaly.csv").set_index("method")
    panels = [("F13-ens MAPE* (%)", f["hane_MAPE"], f["sebeke_MAPE"], "final"),
              ("F13-ens R²", f["hane_R2"], f["sebeke_R2"], "final"),
              ("A3-s2s-norm olay F1", a.loc["A3-s2s-norm", "hane_event_f1_mean"],
               a.loc["A3-s2s-norm", "sebeke_event_f1_mean"], "final"),
              ("A0 z-skoru olay F1", a.loc["A0", "hane_event_f1_mean"], a.loc["A0", "sebeke_event_f1_mean"], "naive")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0))
    for ax, (title, hv, sv, role) in zip(axes, panels):
        ax.bar([0, 1], [hv, sv], color=[ROLE_COLOR[role] + "88", ROLE_COLOR[role]], width=0.6)
        for x, v in zip((0, 1), (hv, sv)):
            ax.text(x, v, tr_num(v, 2 if "MAPE" in title else 3), ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks([0, 1], ["Hane", "Şebeke"])
        ax.set_title(title, loc="left", fontsize=10)
        tr_axis(ax)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Aynı yöntem ve ayarlar, iki toplulaşma düzeyi (test)", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, "G16_hane_vs_sebeke", "Hane ve şebekede aynı yöntemlerin test sonuçları.",
                "results/eld/tables/hane_vs_sebeke_forecast.csv; results/eld/tables/hane_vs_sebeke_anomaly.csv",
                "MAPE* hanede yalnız y > 0,1 kW saatlerde; MAE ölçekler arasında kıyaslanmaz.")


# =============================================================================================
# 5. LEAD
# =============================================================================================
def lead_summary():
    """results/lead/tables/test_summary_val_vs_test.csv (3 seed ortalaması ± std; kume = val / test)."""
    return pd.read_csv(LEAD_TABLES / "test_summary_val_vs_test.csv")


def fig_lead_subtype_examples():
    """LEAD alt tür örnekleri: her alt tür için sabit kuralla seçilmiş bir olay, ±48 saat bağlamla.

    Kural: olay alt türü o tür olan, 3–24 saat uzunluğunda, en küçük event_id'li olay (sonuca bakılmaz).
    Kaynak: data/processed/lead_clean.parquet + src/datasets/lead/features.evaluation_labels (yalnız
    değerlendirme etiketi; model girdisi değil); configs/lead.yaml frozen_min_run.
    """
    cfg = load_config(PROJECT_ROOT / "configs" / "lead.yaml")
    clean = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_file"]).sort_values(
        ["building_id", "timestamp"]).reset_index(drop=True)
    lab = evaluation_labels(clean, cfg["evaluation"]["frozen_min_run"])
    df = pd.concat([clean, lab], axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, kind in zip(axes, ("gap_edge", "frozen", "other")):
        ev = df[df["event_subtype"] == kind].groupby("event_id").size()
        eid = ev[(ev >= 3) & (ev <= 24)].index.min()
        rows = df[df["event_id"] == eid]
        b, s, e = rows["building_id"].iloc[0], rows["timestamp"].min(), rows["timestamp"].max()
        ctx = df[(df["building_id"] == b) & df["timestamp"].between(s - pd.Timedelta(hours=48),
                                                                    e + pd.Timedelta(hours=48))]
        full = ctx.set_index("timestamp")["meter_reading"].asfreq("h")    # eksik saatler boşluk olarak görünsün
        ax.plot(full.index, full.to_numpy(), color="#9AA0A6", lw=1.2)
        m = ctx["subtype"] != "normal"
        for sub in ("gap_edge", "frozen", "other"):
            mm = m & (ctx["subtype"] == sub)
            ax.scatter(ctx.loc[mm, "timestamp"], ctx.loc[mm, "meter_reading"], s=16, color=SUBTYPE_COLOR[sub],
                       zorder=3, edgecolors="white", linewidths=0.4, label=SUBTYPE_LABEL[sub])
        ax.set_title(f"{SUBTYPE_LABEL[kind]}: bina {b}", loc="left")
        ax.set_ylabel("Okuma (kWh)")
        tr_axis(ax)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    handles = [plt.Line2D([], [], marker="o", ls="", color=SUBTYPE_COLOR[k], label=SUBTYPE_LABEL[k])
               for k in SUBTYPE_COLOR]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("LEAD gerçek etiketlerinin alt türleri (boşluklar çizgide kesik görünür)", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, "G17_lead_alt_tur_ornekleri", "LEAD'de üç etiket alt türünden birer örnek olay.",
                "data/processed/lead_clean.parquet; src/datasets/lead/features.py (evaluation_labels)")


LEAD_SHOW = [("L1", "behavior"), ("L1-FE", "full"), ("L1-FE", "behavior"), ("L2-FE", "full"), ("L2-FE", "behavior"),
             ("L5-FE", "full"), ("L5-FE", "behavior"), ("L4", "-"), ("L4-semi", "-"), ("L0-A0", "-"), ("L0-R3", "-"),
             ("IF", "behavior")]


def fig_lead_val_test():
    """LEAD val → test: `other` (birincil) ve genel PR-AUC, model başına val ve test noktası (ok yönü val→test).

    Kaynak: results/lead/tables/test_summary_val_vs_test.csv (3 seed ortalaması). L1-OFF offline olduğu için yok.
    """
    s = lead_summary()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, dilim, title in zip(axes, ("other", "genel"), ("Davranışsal (other) PR-AUC — birincil", "Genel PR-AUC")):
        for i, key in enumerate(LEAD_SHOW):
            part = s[(s["model"] == key[0]) & (s["set"] == key[1]) & (s["dilim"] == dilim)].set_index("kume")
            v, t = part.loc["val", "pr_auc"], part.loc["test", "pr_auc"]
            role = LEAD_ROLE[key[0]]
            ax.annotate("", xy=(t, i), xytext=(v, i), arrowprops=dict(arrowstyle="-|>", color=ROLE_COLOR[role], lw=1.4))
            if key[0] in HYBRID:                                            # hibrit: taralı kare (val boş, test dolu)
                ax.scatter(v, i, marker="s", s=70, facecolor="white", edgecolor=ROLE_COLOR["classic"], hatch="////",
                           linewidth=0.9, zorder=3)
                ax.scatter(t, i, marker="s", s=70, facecolor=ROLE_COLOR["neural"], edgecolor=ROLE_COLOR["classic"],
                           hatch="////", linewidth=0.9, zorder=3)
                continue
            ax.plot(v, i, marker=ROLE_MARKER[role], mfc="white", mec=ROLE_COLOR[role], ms=6, ls="")
            ax.plot(t, i, marker=ROLE_MARKER[role], color=ROLE_COLOR[role], ms=6, ls="")
        base = s[(s["dilim"] == dilim) & (s["kume"] == "test")]["taban"].mean()
        ax.axvline(base, color=MUTED, ls=":", lw=1)
        ax.set_xlabel("PR-AUC (3 seed ortalaması)")
        tr_axis(ax, "x")
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", pad=8)
    axes[0].set_yticks(range(len(LEAD_SHOW)), [LEAD_NAME[k] for k in LEAD_SHOW])
    axes[0].invert_yaxis()
    # Lejant: renk/şekil = rol, boş/dolu = küme (renk tek başına kimlik taşımasın diye şekil de farklı)
    handles = [plt.Line2D([], [], marker=ROLE_MARKER[r], color=ROLE_COLOR[r], ls="", ms=7, label=label)
               for r, label in (("final", "Final model (L1 behavior)"), ("classic", "LightGBM / ağaç (L1-FE, IF)"),
                                ("neural", "Sinir ağı (L2-FE, L4)"), ("naive", "Referans (z-skoru, kural)"))]
    handles.insert(3, hybrid_patch("Hibrit LightGBM+GRU (L5-FE)"))
    handles += [plt.Line2D([], [], marker="o", mfc="white", mec=INK, ls="", ms=7, label="Boş = val"),
                plt.Line2D([], [], marker="o", color=INK, ls="", ms=7, label="Dolu = test (ok val → test)"),
                plt.Line2D([], [], color=MUTED, ls=":", lw=1.2, label="Taban (test) = rastgele tahmin düzeyi")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.12), fontsize=8.5)
    fig.suptitle("LEAD: val'den teste PR-AUC değişimi, model başına", x=0.01, ha="left", y=1.02)
    save_figure(fig, "G18_lead_val_test", "LEAD'de val'den teste PR-AUC değişimi (davranışsal ve genel).",
                "results/lead/tables/test_summary_val_vs_test.csv",
                "Sapmanın olası nedeni parça bileşimidir (lead_sonuclar.md §6.1); final model testte değiştirilmedi.")


def fig_lead_subtype_prauc():
    """LEAD test PR-AUC, alt tür (dilim) × model; her dilimde rastgele skorun beklenen değeri (taban) çizgisi.

    Kaynak: results/lead/tables/test_summary_val_vs_test.csv (kume == test).
    """
    s = lead_summary()
    s = s[s["kume"] == "test"]
    keys = [("L1", "behavior"), ("L1-FE", "full"), ("L2-FE", "full"), ("L5-FE", "full"), ("L4", "-"), ("L0-R3", "-")]
    dilims = ["gap_edge", "frozen", "other"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, d in zip(axes, dilims):
        part = s[s["dilim"] == d]
        for i, key in enumerate(keys):
            r = part[(part["model"] == key[0]) & (part["set"] == key[1])].iloc[0]
            role = LEAD_ROLE[key[0]]
            style = (dict(color=ROLE_COLOR["neural"], hatch="///", edgecolor=ROLE_COLOR["classic"], linewidth=0)
                     if key[0] in HYBRID else dict(color=ROLE_COLOR[role]))
            ax.barh(i, r["pr_auc"], xerr=r["pr_auc_std"], height=0.6, error_kw=dict(ecolor=INK, capsize=2, lw=1),
                    **style)
        base = part["taban"].mean()
        ax.axvline(base, color=SUBTYPE_COLOR[d], ls="--", lw=1.5)
        base_text = f"{base:.4f}".replace(".", ",")                       # ondalık (bilimsel gösterim yok)
        ax.text(base, len(keys) - 0.45, f" taban {base_text}", fontsize=8, color=INK, va="bottom")
        ax.set_title(SUBTYPE_LABEL[d] + ("\n(x ölçeği farklı: 0–0,15)" if d == "other" else ""), loc="left",
                     color=INK, pad=8)
        ax.set_xlabel("PR-AUC (test, 3 seed ort. ± std)")
        ax.set_xlim(0, 1 if d != "other" else None)             # other küçük: kendi ölçeği (panel başlığında yazılı)
        tr_axis(ax, "x")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(keys)), [LEAD_NAME[k] for k in keys])
    axes[0].invert_yaxis()
    fig.suptitle("LEAD test PR-AUC'si alt tür bazında (kesikli çizgi = taban, rastgele tahmin düzeyi)",
                 x=0.01, ha="left", y=1.04)
    handles = [Patch(color=ROLE_COLOR[k], label=l) for k, l in
               (("final", "Final model"), ("classic", "LightGBM / ağaç"), ("neural", "Sinir ağı"))]
    handles += [hybrid_patch(), Patch(color=ROLE_COLOR["naive"], label="Referans (kural)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
    save_figure(fig, "G19_lead_alt_tur_prauc", "LEAD test PR-AUC'si alt tür bazında, taban değerleriyle.",
                "results/lead/tables/test_summary_val_vs_test.csv")


def fig_lead_curves():
    """LEAD ROC ve PR eğrileri (test, bölme seed 42): genel ve davranışsal (other) dilim.

    Skorlar kayıtlı final test çıktısı (results/lead/scores/test_bina_42_*.npy); etiket ve alt tür
    lead_clean.parquet + evaluation_labels; test binaları building_split(seed 42) — app/lead_services.py ile
    aynı hizalama (temiz tablo bina-zaman sıralı). Yalnız eğri çizilir; eğri altı alan hesaplanıp yazılmaz.
    `other` dilimi: pozitif = other saatleri, negatif = bütün normal saatler (protokol §3).
    """
    cfg = load_config(PROJECT_ROOT / "configs" / "lead.yaml")
    clean = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_file"]).sort_values(
        ["building_id", "timestamp"]).reset_index(drop=True)
    sub = evaluation_labels(clean, cfg["evaluation"]["frozen_min_run"])["subtype"].to_numpy()
    seed = SEEDS[0]
    split = building_split(np.sort(clean["building_id"].unique()), seed, cfg["split"]["n_val"], cfg["split"]["n_test"])
    test = clean["building_id"].isin(split["test"]).to_numpy()
    y_all, sub_t = clean.loc[test, "anomaly"].to_numpy(), sub[test]
    # L5-FE yok: seed 42'de GRU ağırlığı 0, eğrisi L1-FE ile aynı (lead_val_ozet.md §3)
    keys = [("L1", "behavior"), ("L1-FE", "full"), ("L2-FE", "full"), ("L4", "-"), ("L0-A0", "-")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, dilim in enumerate(("genel", "other")):
        if dilim == "genel":
            keep, y = np.ones(len(y_all), bool), y_all
        else:
            keep = (sub_t == "other") | (sub_t == "normal")
            y = (sub_t[keep] == "other").astype(int)
        for key in keys:
            score = np.load(LEAD_SCORES / f"test_bina_{seed}_{key[0]}_{key[1]}.npy")
            if len(score) != len(test.nonzero()[0]):
                raise ValueError(f"{key}: skor uzunluğu test satırıyla uyuşmuyor")
            s = score[keep]
            ok = np.isfinite(s)
            role = LEAD_ROLE[key[0]]
            ls = {"naive": "--"}.get(role, "-.") if key[0] == "L4" or role == "naive" else "-"   # aynı rol, farklı stil
            style = dict(color=ROLE_COLOR[role], lw=1.8, ls=ls, label=LEAD_NAME[key])
            fpr, tpr, _ = roc_curve(y[ok], s[ok])
            prec, rec, _ = precision_recall_curve(y[ok], s[ok])
            for ax, (xs, ys) in ((axes[0, col], (fpr, tpr)), (axes[1, col], (rec, prec))):
                if key[0] in HYBRID:                                        # hibrit: yeşil çizgi + mor kesikli üst çizgi
                    ax.plot(xs, ys, color=ROLE_COLOR["neural"], lw=2.2)
                    ax.plot(xs, ys, color=ROLE_COLOR["classic"], lw=2.2, ls=(0, (3, 3)))
                else:
                    ax.plot(xs, ys, **style)
        axes[0, col].plot([0, 1], [0, 1], color=GRID, lw=1)
        axes[1, col].axhline(y.mean(), color=GRID, lw=1.2)
        axes[0, col].set_title(f"ROC — {'Genel' if dilim == 'genel' else 'Davranışsal (other)'}", loc="left")
        axes[1, col].set_title(f"PR — {'Genel' if dilim == 'genel' else 'Davranışsal (other)'} "
                               "(gri çizgi = taban)", loc="left")
        axes[0, col].set_xlabel("Yanlış pozitif oranı")
        axes[0, col].set_ylabel("Doğru pozitif oranı (duyarlılık)")
        axes[1, col].set_xlabel("Duyarlılık (recall)")
        axes[1, col].set_ylabel("Kesinlik (precision)")
        for ax in axes[:, col]:
            tr_axis(ax)
            tr_axis(ax, "x")
    handles = []
    for key in keys:                                                        # lejant: her eğri bir kez
        role = LEAD_ROLE[key[0]]
        if key[0] in HYBRID:
            handles.append(plt.Line2D([], [], color=ROLE_COLOR["neural"], lw=2.2,
                                      label=LEAD_NAME[key].replace("LightGBM+GRU", "LightGBM+GRU (hibrit)")))
            handles.append(plt.Line2D([], [], color=ROLE_COLOR["classic"], lw=2.2, ls=(0, (3, 3)),
                                      label="  (yeşil + mor kesikli = hibrit)"))
        else:
            ls = {"naive": "--"}.get(role, "-.") if key[0] == "L4" or role == "naive" else "-"
            handles.append(plt.Line2D([], [], color=ROLE_COLOR[role], lw=1.8, ls=ls, label=LEAD_NAME[key]))
    axes[0, 0].legend(handles=handles, loc="lower right", fontsize=8)
    fig.suptitle(f"LEAD test eğrileri, bölme seed {seed} (kayıtlı skorlardan)", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, "G20_lead_roc_pr", "LEAD test ROC ve PR eğrileri (seed 42), genel ve davranışsal dilim.",
                "results/lead/scores/test_bina_42_*.npy; data/processed/lead_clean.parquet; "
                "src/datasets/lead/splits.py",
                "Yalnız eğri çizildi; eğri altı alanlar rapora results/lead/tables/test_results.csv'den alınır. "
                "L5-FE çizilmedi, çünkü seed 42'de GRU ağırlığı 0 ve eğrisi L1-FE ile aynı (lead_val_ozet.md §3).")


def fig_shap():
    """SHAP özeti (LEAD, LightGBM L1-FE): dilim başına en önemli öznitelikler, ortalama |SHAP| (kayıtlı çıktı).

    Kaynak: results/lead/tables/fe_shap_slices.csv (seed × dilim × ilk 10). Seed'ler arası ortalama alınır;
    bir özniteliğin bulunmadığı seed 0 sayılmaz, kaç seed'de ilk 10'da olduğu etikette yazılır.
    """
    sh = pd.read_csv(LEAD_TABLES / "fe_shap_slices.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0))
    for ax, d in zip(axes, ("gap_edge", "frozen", "other")):
        part = sh[sh["dilim"] == d].groupby("oznitelik")["shap_ort_abs"].agg(["mean", "count"])
        part = part.sort_values("mean").tail(8)
        ax.barh(range(len(part)), part["mean"], color=SUBTYPE_COLOR[d], height=0.6)
        ax.set_yticks(range(len(part)), [f"{n} ({c}/3)" for n, c in zip(part.index, part["count"])], fontsize=8.5)
        ax.set_title(SUBTYPE_LABEL[d], loc="left")
        ax.set_xlabel("Ortalama |SHAP| (log-odds)")
        tr_axis(ax, "x")
        ax.grid(axis="y", visible=False)
    fig.suptitle("LEAD L1-FE (test sonrası gözlem modeli, final değil): dilim başına en önemli öznitelikler\n"
                 "SHAP, train içi tutulan katlar; parantez = ilk 10'da olduğu seed sayısı", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, "G21_lead_shap", "LEAD'de alt tür bazında en önemli öznitelikler (SHAP, kayıtlı çıktı).",
                "results/lead/tables/fe_shap_slices.csv",
                "Gösterilen model L1-FE'dir (test sonrası gözlem modeli), final model L1 behavior DEĞİLDİR. Final "
                "modelin kayıtlı SHAP çıktısı yok; SHAP yeniden hesaplanmadı.")


def fig_nn_vs_other():
    """Her veri setinde en iyi sinir ağı ve en iyi diğer (klasik ML / ağaç) model, test (betimleyici).

    Hane: results/tables/final_forecast_val_vs_test.csv (test MAE; naif modeller dışarıda, SN168 referans).
    ELD: results/eld/tables/forecast_test_results.csv (test MAE, seed'ler ortalaması; MW).
    LEAD: results/lead/tables/test_summary_val_vs_test.csv (test `other` PR-AUC, nedensel modeller; L1-OFF, IF yok).
    "En iyi" burada testte betimleyicidir; final seçim val'de yapıldı (seçim değildir).
    """
    t = pd.read_csv(RES / "tables" / "final_forecast_val_vs_test.csv")
    t["role"] = t["group"].map(forecast_role)
    nn = t[t["role"].isin(["final", "neural"])].sort_values("test_MAE_mean").iloc[0]
    ot = t[t["role"] == "classic"].sort_values("test_MAE_mean").iloc[0]
    sn = t[t["group"].str.contains("Seasonal Naive 168")].iloc[0]
    e = pd.read_csv(RES / "eld" / "tables" / "forecast_test_results.csv")
    e["base"] = e["exp_id"].str.replace(r"-s\d+$", "", regex=True)
    em = e.groupby(["base", "model"], as_index=False)["MAE"].mean()
    em["role"] = em["model"].map(forecast_role)
    enn = em[em["role"].isin(["final", "neural"])].sort_values("MAE").iloc[0]
    eot = em[em["role"] == "classic"].sort_values("MAE").iloc[0]
    esn = em[em["model"].str.contains("Seasonal Naive 168")].iloc[0]
    s = lead_summary()
    s = s[(s["kume"] == "test") & (s["dilim"] == "other") & ~s["model"].isin(["L1-OFF", "IF"])]
    s = s[s.apply(lambda r: (r["model"], r["set"]) in LEAD_NAME, axis=1)]
    lfin = s[(s["model"] == "L1") & (s["set"] == "behavior")].iloc[0]                        # final model
    lnn = s[s["model"].isin(["L2-FE", "L4", "L4-semi"])].sort_values("pr_auc").iloc[-1]    # yalnız sinir ağı
    lhy = s[s["model"] == "L5-FE"].sort_values("pr_auc").iloc[-1]                          # hibrit LightGBM+GRU
    lot = s[s["model"] == "L1-FE"].sort_values("pr_auc").iloc[-1]                          # ağaç (final dışı)
    panels = [("Hane tahmin: test MAE (kW) ↓", [(nn["group"], nn["test_MAE_mean"], nn["role"]),
                                             (ot["group"], ot["test_MAE_mean"], "classic"),
                                             (sn["group"], sn["test_MAE_mean"], "naive")], 3),
              ("Şebeke tahmin: test MAE (MW) ↓", [(enn["model"], enn["MAE"] / 1000, enn["role"]),
                                               (eot["model"], eot["MAE"] / 1000, "classic"),
                                               (esn["model"], esn["MAE"] / 1000, "naive")], 2),
              ("LEAD: test other PR-AUC ↑", [(LEAD_NAME[("L1", "behavior")], lfin["pr_auc"], "final"),
                                            (LEAD_NAME[(lnn["model"], lnn["set"])], lnn["pr_auc"], "neural"),
                                            (LEAD_NAME[(lhy["model"], lhy["set"])], lhy["pr_auc"], "hybrid"),
                                            (LEAD_NAME[(lot["model"], lot["set"])], lot["pr_auc"], "classic")], 3)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (title, bars, digits) in zip(axes, panels):
        for i, (name, value, role) in enumerate(bars):
            if role == "hybrid":                                            # hibrit: yeşil zemin + mor tarama
                ax.barh(i, value, color=ROLE_COLOR["neural"], height=0.55, hatch="///",
                        edgecolor=ROLE_COLOR["classic"], linewidth=0)
            else:
                ax.barh(i, value, color=ROLE_COLOR[role], height=0.55)
            ax.text(value, i, " " + tr_num(value, digits), va="center", fontsize=8.5)
        names = [n.replace(" (final)", "\n(final)").replace("LightGBM+GRU", "LightGBM+GRU\n(hibrit)") for n, _, _ in bars]
        ax.set_yticks(range(len(bars)), names, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10)
        ax.margins(x=0.25)
        tr_axis(ax, "x")
        ax.grid(axis="y", visible=False)
    handles = [Patch(color=ROLE_COLOR[k], label=l) for k, l in
               (("final", "Final model"), ("neural", "Sinir ağı (final değil)"))]
    handles.append(Patch(facecolor=ROLE_COLOR["neural"], edgecolor=ROLE_COLOR["classic"], hatch="///", lw=0,
                         label="Hibrit (LightGBM+GRU)"))
    handles += [Patch(color=ROLE_COLOR[k], label=l) for k, l in
                (("classic", "Klasik ML / ağaç"), ("naive", "Naif referans"))]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Sinir ağları ve diğer modeller, test (betimleyici; final seçimler val'de yapıldı)", x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, "G22_sinir_agi_vs_diger", "Her veri setinde en iyi sinir ağı ile en iyi klasik/ağaç model.",
                "results/tables/final_forecast_val_vs_test.csv; results/eld/tables/forecast_test_results.csv; "
                "results/lead/tables/test_summary_val_vs_test.csv",
                "Bu grafikteki 'en iyi' testte betimleyicidir, seçim değildir. Hanede sinir ağı ailesine F13-ens "
                "(iki sinir ağının topluluğu) dahildir. LEAD panelinde final model L1 behavior her zaman gösterilir; "
                "L5-FE hibrit (LightGBM+GRU) olarak ayrı etiketlidir (iki seed'de GRU ağırlığı 0, lead_val_ozet.md §3). "
                "Offline L1-OFF ve literatür referansı IF dışarıda.")


def parse_lead_literature():
    """docs/lead_sonuclar.md §5 tablosundan literatür ROC-AUC değerleri (yalnız tek sayı içeren satırlar)."""
    text = (PROJECT_ROOT / "docs" / "lead_sonuclar.md").read_text(encoding="utf-8")
    section = text.split("## 5. Literatür kıyası")[1].split("## 6.")[0]
    out = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[0] in ("kaynak", "---") or "Bizim" in cells[0]:
            continue
        if re.fullmatch(r"\d+,\d+", cells[1]):                              # ör. "0,9866"
            out.append((cells[0], float(cells[1].replace(",", ".")), cells[2], cells[1]))   # son: kaynaktaki yazım
    return out


def fig_literature():
    """Literatür kıyası (LEAD, genel ROC-AUC): literatür değerleri ve bizim test değerlerimiz, koşul farkı etiketli.

    Literatür: docs/lead_sonuclar.md §5 (Kaggle birincisi: Fu vd. 2022; Tech Science: Buaprakhong vd. 2026 — künyeler kaynakca.md'de doğrulandı). Bizim: results/lead/
    tables/test_summary_val_vs_test.csv (L1 behavior final, L1-FE full ve L5-FE full test sonrası gözlem,
    L1-OFF offline). Hane için literatür sayıları docs/*_sonuclar.md'de olmadığından bu grafikte yok (açık soru).
    """
    lit = parse_lead_literature()
    s = lead_summary()
    s = s[(s["kume"] == "test") & (s["dilim"] == "genel")]

    def ours(model, fset):
        r = s[(s["model"] == model) & (s["set"] == fset)].iloc[0]
        return r["roc_auc"], r["roc_auc_std"]

    rows = []
    for name, value, cond, text in lit:
        short = "Kaggle LEAD birincisi (Fu vd., BuildSys 2022)" if "Kaggle" in name else "Buaprakhong vd., Energy Eng. 2026"
        rows.append((short, value, None, "lit", ("206 görülmemiş bina, nedensellik kısıtı yok" if "Kaggle" in name
                     else "bölme/öznitelik koşulu bilinmiyor"), text))
    rows += [("Bizim L1-OFF (offline)", *ours("L1-OFF", "full"), "classic", "iki yönlü öznitelik; seçime girmedi", None),
             ("Bizim L5-FE full", *ours("L5-FE", "full"), "neural", "test sonrası gözlem; nedensel", None),
             ("Bizim L1-FE full", *ours("L1-FE", "full"), "classic", "test sonrası gözlem; nedensel", None),
             ("Bizim final L1 behavior", *ours("L1", "behavior"), "final", "nedensel; val'de seçildi", None)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (name, v, sd, kind, cond, text) in enumerate(rows):
        color = MUTED if kind == "lit" else ROLE_COLOR[kind]
        ax.errorbar(v, i, xerr=sd, fmt="D" if kind == "lit" else ROLE_MARKER[kind], ms=8, color=color, capsize=3)
        label = text if text else tr_num(v, 3)                               # literatür: kaynaktaki yazımla aynen
        right_side = v > 0.95                                                # sağ kenara yakınsa yazı sola açılır
        ax.text(v + (0.004 if not right_side else -0.004), i + 0.33, f"{label} · {cond}",
                ha="left" if not right_side else "right", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlabel("Genel ROC-AUC (bizimkiler: test, 3 seed ort. ± std)")
    lo = min(r[1] for r in rows)
    ax.set_xlim(lo - 0.03, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    tr_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_title("LEAD: literatür ve bizim sonuçlar — koşullar farklı, doğrudan 'daha iyi/kötü' kıyası yapılmaz",
                 loc="left")
    save_figure(fig, "G23_literatur_kiyas", "LEAD genel ROC-AUC: literatür değerleri ve bizim sonuçlar, koşul farklarıyla.",
                "docs/lead_sonuclar.md §5; results/lead/tables/test_summary_val_vs_test.csv; Kaggle 0,9866: Fu, Arjunan & "
                "Miller, BuildSys 2022, doi:10.1145/3563357.3566147 (değer bildirinin özetinde: private leaderboard ROC-AUC)",
                "Literatür künyeleri Crossref ile doğrulandı (docs/rapor/kaynakca.md); Buaprakhong vd. 0,952 değeri tam metinde (ensemble AUC-ROC) ve kullanıcı tarafından elle kontrol edildi (2026-11-28). "
                "Hane literatür kıyası açık soru 7'ye bağlı olduğu için eklenmedi.")


# =============================================================================================
# 6. Tablolar
# =============================================================================================
def tables(frame, config):
    """Rapor tabloları (CSV + MD). Her tablonun kaynağı save_table çağrısında yazılıdır."""
    # T1 — veri setleri özeti. Hane: data/processed/hourly.parquet (betikle sayıldı); ELD: eld_data_report.csv;
    # LEAD: dataset_summary.csv.
    eld = pd.read_csv(RES / "eld" / "tables" / "eld_data_report.csv").iloc[0]
    eld_period = load_config(PROJECT_ROOT / "configs" / "eld.yaml")["eld"]          # start / end
    ds = pd.read_csv(LEAD_TABLES / "dataset_summary.csv").set_index("ölçü")["değer"]
    t1 = pd.DataFrame([
        {"Veri seti": "Hane (UCI IHEPC)", "Birim": "tek hane", "Saat / satır": len(frame),
         "Dönem": f"{frame.index.min():%Y-%m-%d} – {frame.index.max():%Y-%m-%d}",
         "Doldurulan saat": int(frame["is_imputed"].sum()), "Etiket": "yok (sentetik enjeksiyon)"},
        {"Veri seti": "Şebeke (UCI ELD)", "Birim": f"{int(eld['clients_selected'])} / {int(eld['clients_total'])} müşteri",
         "Saat / satır": int(eld["hours"]), "Dönem": f"{eld_period['start']} – {eld_period['end']}",
         "Doldurulan saat": int(eld["imputed_hours"]), "Etiket": "yok (sentetik enjeksiyon)"},
        {"Veri seti": "LEAD1.0", "Birim": f"{ds['bina']} bina", "Saat / satır": ds["temiz satır"],
         "Dönem": f"{ds['ilk saat'][:10]} – {ds['son saat'][:10]}", "Doldurulan saat": "doldurulmaz",
         "Etiket": f"gerçek; anomali oranı {tr_num(float(ds['anomali oranı (temiz, saat)']), 4)}"}])
    save_table(t1, "T01_veri_setleri", "Veri setlerinin özeti",
               "data/processed/hourly.parquet (hane, betikle sayıldı); results/eld/tables/eld_data_report.csv; "
               "results/lead/tables/dataset_summary.csv")

    # T2 — bölme tablosu. Tarihler config'ten; pencere sayıları: val results/tables/eval_consistency_val.csv,
    # test results/tables/forecast_test_results.csv (windows), ELD results/eld/tables/forecast_test_results.csv.
    sp, eld_sp = config["split"], load_config(PROJECT_ROOT / "configs" / "eld.yaml")["split"]
    val_win = int(pd.read_csv(RES / "tables" / "eval_consistency_val.csv")["windows"].iloc[0])
    test_win = int(pd.read_csv(RES / "tables" / "forecast_test_results.csv")["windows"].iloc[0])
    eld_win = int(pd.read_csv(RES / "eld" / "tables" / "forecast_test_results.csv")["windows"].iloc[0])
    rows = []
    for key in ("train", "val_dev", "val_hold", "test"):
        part = period(frame, sp[key])
        rows.append({"Veri": "Hane", "Küme": PERIOD_LABEL[key], "Başlangıç": sp[key]["start"], "Bitiş": sp[key]["end"],
                     "Saat": len(part), "Doldurulan saat": int(part["is_imputed"].sum()),
                     "Değerlendirilen pencere": {"test": test_win}.get(key, "")})
    rows[1]["Değerlendirilen pencere"] = f"{val_win} (val-dev + val-hold)"
    eld_cfg = load_config(PROJECT_ROOT / "configs" / "eld.yaml")
    eld_frame = pd.read_parquet(PROJECT_ROOT / eld_cfg["paths"]["processed_file"])   # şebeke saatlik seri (okuma)
    for key in ("train", "val", "test"):
        part = period(eld_frame, eld_sp[key])
        rows.append({"Veri": "Şebeke", "Küme": PERIOD_LABEL[key], "Başlangıç": eld_sp[key]["start"],
                     "Bitiş": eld_sp[key]["end"], "Saat": len(part), "Doldurulan saat": int(part["is_imputed"].sum()),
                     "Değerlendirilen pencere": eld_win if key == "test" else ""})
    save_table(pd.DataFrame(rows), "T02_bolme", "Kronolojik bölme: tarihler ve örnek sayıları",
               "configs/config.yaml, configs/eld.yaml; data/processed/hourly.parquet ve eld_hourly.parquet (saat sayımı); "
               "results/tables/eval_consistency_val.csv, forecast_test_results.csv; results/eld/tables/forecast_test_results.csv",
               "Pencere = doldurulmuş hedef içermeyen 24 saatlik hedef penceresi.")

    # T3 — final sinir ağlarının hiperparametreleri: checkpoint metadata'sı (forecast sözlüğü) ve LEAD L2.
    hp = []
    for exp in ("F10-opt", "F5-opt", "F6-C"):
        ck = load_checkpoint(exp)
        fc = ck["forecast"]
        hp.append({"Model": exp, "Mimari": ck["model_name"], "Girdi": f"{fc['lookback']} × {len(ck['features'])}",
                   "Ufuk": fc["horizon"], "Gizli × katman": f"{fc['hidden']} × {fc['layers']}",
                   "Dropout": round(fc["dropout"], 3), "lr": fc["lr"], "Weight decay": fc["weight_decay"],
                   "Batch": fc["batch_size"], "Kayıp": fc["loss"], "Karıştırma": fc["shuffle_train"]})
    ae = load_config(PROJECT_ROOT / "configs" / "config.yaml")["anomaly"]["ae"]
    hp.append({"Model": "A2 LSTM-AE", "Mimari": "lstm-ae", "Girdi": f"{ae['window']} × 1", "Ufuk": "–",
               "Gizli × katman": f"{ae['hidden']} → {ae['latent']}", "Dropout": ae["dropout"], "lr": ae["lr"],
               "Weight decay": ae["weight_decay"], "Batch": ae["batch_size"], "Kayıp": "mse", "Karıştırma": "–"})
    # LEAD L2: üç bölme seed'inde Optuna ayrı ayar seçti → tek satır, seed'e göre aralık (ayrıntı dipnotta).
    l2 = sorted(lead_l2_params().items())
    shapes = list(dict.fromkeys(f"{p['hidden']} × {p['layers']}" for _, p in l2))        # tekrarsız, seed sırasıyla
    batches = sorted({p["batch_size"] for _, p in l2})

    def span(name):
        """Seed'ler arası en küçük–en büyük değer, Türkçe ondalıkla."""
        values = [p[name] for _, p in l2]
        return f"{tr_num(min(values))}–{tr_num(max(values))}"
    hp.append({"Model": f"LEAD L2 ({len(l2)} seed)", "Mimari": "gru-sınıflandırıcı", "Girdi": "48 × C", "Ufuk": "–",
               "Gizli × katman": " / ".join(shapes), "Dropout": span("dropout"), "lr": span("lr"),
               "Weight decay": lead_weight_decay(), "Batch": " / ".join(map(str, batches)), "Kayıp": "ağırlıklı BCE",
               "Karıştırma": "–"})
    save_table(pd.DataFrame(hp), "T03_hiperparametreler", "Sinir ağı modellerinin hiperparametreleri",
               "models/F10-opt_best.pt, F5-opt_best.pt, F6-C_best.pt (forecast metadata); configs/config.yaml (anomaly.ae); "
               "results/lead/experiments.csv (L2, full); src/pipelines/lead_models.py (train_classifier, weight decay)",
               "F10-opt tek katmanlı olduğu için kayıtlı dropout katmanlar arasında uygulanmaz (src/models/seq2seq.py: "
               "dropout yalnız layers > 1 iken); etkin değer 0'dır. LEAD L2 satırındaki aralıklar, üç bölme seed'inde "
               "Optuna ile ayrı ayrı seçilen değerlerdir; weight decay train_classifier içinde sabittir.")

    # T4 — hane tahmin val ve test. Kaynak: results/tables/final_forecast_val_vs_test.csv.
    f = pd.read_csv(RES / "tables" / "final_forecast_val_vs_test.csv")
    t4 = pd.DataFrame({"Model": f["group"], "Seed": f["n_seeds"], "Val MAE": f["val_MAE_mean"],
                       "Test MAE": f["test_MAE_mean"], "Test MAE std": f["test_MAE_std"], "Val RMSE": f["val_RMSE_mean"],
                       "Test RMSE": f["test_RMSE_mean"], "Val R²": f["val_R2_mean"], "Test R²": f["test_R2_mean"],
                       "SN168'e göre val (%)": f["val_vs_SN168_pct"], "SN168'e göre test (%)": f["test_vs_SN168_pct"]})
    # Yüzde sütunları 1 ondalık (metindeki %25,6 / %26,0 ile aynı), std 3 ondalık (diğer kW sütunlarıyla aynı).
    save_table(t4, "T04_hane_tahmin_val_test", "Hane tahmini: val ve test (24 saat ufuk, kW)",
               "results/tables/final_forecast_val_vs_test.csv",
               digits={"Test MAE std": 3, "SN168'e göre val (%)": 1, "SN168'e göre test (%)": 1})

    # T5 — hane anomali. Kaynak: results/tables/final_anomaly_val_vs_test.csv.
    a = pd.read_csv(RES / "tables" / "final_anomaly_val_vs_test.csv")
    piv = a.pivot_table(index=["scenario", "method"], columns="split", values="event_f1_mean").reset_index()
    test = a[a["split"] == "test"].set_index(["scenario", "method"])
    piv["test PR-AUC"] = [test.loc[(s, m), "pr_auc_mean"] for s, m in zip(piv["scenario"], piv["method"])]
    piv["test ROC-AUC"] = [test.loc[(s, m), "roc_auc_mean"] for s, m in zip(piv["scenario"], piv["method"])]
    piv = piv.rename(columns={"method": "Yöntem", "val_dev": "val-dev olay F1",
                              "val_hold": "val-hold olay F1", "test": "test olay F1"})
    cols = ["Yöntem", "val-dev olay F1", "val-hold olay F1", "test olay F1", "test PR-AUC", "test ROC-AUC"]
    # Ana senaryo metindeki tabloda; zor senaryo rapor ekinde (Ek A) ayrı tablo.
    save_table(piv[piv["scenario"] == "main"][cols], "T05_hane_anomali",
               "Hane anomali (ana senaryo): olay F1 (val-dev / val-hold / test) ve test PR-AUC, ROC-AUC",
               "results/tables/final_anomaly_val_vs_test.csv", "Final yöntem A3-s2s-norm; val 10, test 5 seed ortalaması.")
    save_table(piv[piv["scenario"] == "hard"][cols], "T05z_hane_anomali_zor",
               "Hane anomali (zor senaryo): olay F1 (val-dev / val-hold / test) ve test PR-AUC, ROC-AUC",
               "results/tables/final_anomaly_val_vs_test.csv",
               "Eşikler ana senaryonun val-dev seçimidir; val 10, test 5 seed ortalaması.")

    # T6 — LEAD ana tablo: other ve genel, val ve test. Kaynak: test_summary_val_vs_test.csv.
    s = lead_summary()
    rows = []
    for key in LEAD_SHOW + [("L1-OFF", "full")]:
        r = {"Model": LEAD_NAME[key]}
        for d in ("other", "genel"):
            for k in ("val", "test"):
                x = s[(s["model"] == key[0]) & (s["set"] == key[1]) & (s["dilim"] == d) & (s["kume"] == k)].iloc[0]
                r[f"{d} PR-AUC {k}"] = x["pr_auc"]
        x = s[(s["model"] == key[0]) & (s["set"] == key[1]) & (s["dilim"] == "genel") & (s["kume"] == "test")].iloc[0]
        r["genel ROC-AUC test"] = x["roc_auc"]
        rows.append(r)
    t6 = pd.DataFrame(rows)
    save_table(t6, "T06_lead_val_test", "LEAD: davranışsal (other) ve genel PR-AUC, val ve test",
               "results/lead/tables/test_summary_val_vs_test.csv",
               "3 seed ortalaması. L1-OFF offline, yalnız literatür kıyası; seçime girmedi.",
               digits={c: 3 for c in t6.columns if c != "Model"})       # bütün satırlar 3 ondalık (0,00734 → 0,007)

    # T7 — LEAD test, alt türler + taban. Kaynak: test_summary_val_vs_test.csv (kume == test).
    st = s[s["kume"] == "test"]
    rows = []
    for d in ("gap_edge", "frozen", "other", "genel"):     # paylaşılan/tekil dilimleri metinde kullanılmadığı için yok
        part = st[st["dilim"] == d]
        r = {"Dilim": d, "Taban": part["taban"].mean()}
        for key in [("L1", "behavior"), ("L1-FE", "full"), ("L2-FE", "full"), ("L5-FE", "full"), ("L4", "-")]:
            r[LEAD_NAME[key]] = part[(part["model"] == key[0]) & (part["set"] == key[1])]["pr_auc"].iloc[0]
        rows.append(r)
    save_table(pd.DataFrame(rows), "T07_lead_alt_turler", "LEAD test PR-AUC'si dilim bazında (taban = pozitif oranı)",
               "results/lead/tables/test_summary_val_vs_test.csv")

    # T8 — test sonrası gözlemler (final sonuç DEĞİL). LEAD: test_summary_val_vs_test.csv; A6: a6_val_summary.csv.
    rows = []
    for key in [("L1", "behavior"), ("L1-FE", "full"), ("L5-FE", "full")]:
        r = {"Gözlem": "LEAD test", "Model": LEAD_NAME[key]}
        for d, m in (("other", "pr_auc"), ("genel", "pr_auc"), ("genel", "roc_auc")):
            r[f"{d} {m.replace('_', '-').upper()}"] = st[(st["model"] == key[0]) & (st["set"] == key[1]) &
                                                       (st["dilim"] == d)][m].iloc[0]
        rows.append(r)
    a6 = pd.read_csv(RES / "tables" / "a6_val_summary.csv")
    for r6 in a6[a6["split"] == "val_hold"].itertuples():
        name = {"A6-dual-floor": "A6-dual+taban"}.get(r6.method, r6.method)      # metindeki adla aynı
        rows.append({"Gözlem": "Hane val-hold (A6, test sonrası)", "Model": name, "olay F1": r6.event_f1_mean})
    save_table(pd.DataFrame(rows), "T08_test_sonrasi_gozlemler", "Test sonrası gözlemler (final sonuç değildir)",
               "results/lead/tables/test_summary_val_vs_test.csv; results/tables/a6_val_summary.csv",
               "A6-dual+taban'daki taban kuralı ders dışından bir öğretim üyesinin önerisidir (v2). "
               "A6 varyantları test kümesinde çalıştırılmadı.")


def update_readme_rows():
    """--only modunda: figures/README.md'de yalnız yeniden üretilen görsellerin satırlarını değiştirir."""
    path = FIG_DIR / "README.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    for name, desc, source, note in FIGURES:
        new = f"| `{name}` | {desc} | {source} | {note} |"
        lines = [new if line.startswith(f"| `{name}` |") else line for line in lines]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_readme():
    """docs/rapor/figures/README.md: her görsel için bir satır açıklama + kaynak (+ not)."""
    lines = ["# Rapor görselleri", "",
             "`python scripts/build_report_assets.py` ile üretildi (300 dpi PNG). Yalnız `results/` ve `data/` okunur; "
             "model eğitilmez. Tek istisna G11: kayıtlı checkpoint'lerle çıkarım (aşağıda). Renkler rol bazlıdır: "
             "mavi = final model, yeşil = diğer sinir ağı, mor = klasik ML / ağaç, gri kesikli = naif referans; "
             "LEAD alt türleri turuncu (boşluk kenarı), gök mavisi (donmuş), vermilyon (davranışsal).", "",
             "| Görsel | Açıklama | Kaynak | Not |", "|---|---|---|---|"]
    for name, desc, source, note in FIGURES:
        lines.append(f"| `{name}` | {desc} | {source} | {note} |")
    lines += ["", "Tablolar `docs/rapor/tables/` altında (CSV ham değer, MD Türkçe ondalık):", ""]
    lines += [f"- `{n}`: {t} — {s}" for n, t, s in TABLES]
    (FIG_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """Bütün görselleri ve tabloları üretir; README'yi yazar.

    --only G01,G04: yalnız adı verilen görseller yeniden üretilir; tablolar ve README'ye dokunulmaz
    (görsel açıklamaları değişmediği sürece README zaten günceldir).
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="virgülle ayrılmış görsel kodları, ör. G01,G04")
    parser.add_argument("--tables", action="store_true", help="yalnız tabloları (T01–T08) yeniden üretir")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)                  # çıkarım deterministik ve hafif
    frame, config = load_household()
    if args.tables:
        tables(frame, config)
        return
    if args.only:
        builders = {"G01": fig_system_flow, "G02": fig_seq2seq, "G03": fig_lstm, "G04": fig_gru,
                    "G05": fig_autoencoder, "G06": fig_residual_flow,
                    "G07": lambda: fig_household_pattern(frame, config), "G08": lambda: fig_sample_series(frame, config),
                    "G09": lambda: fig_split_timeline(config), "G10": fig_lead_split,
                    "G11": lambda: fig_forecast_week(frame, config), "G12": fig_forecast_comparison,
                    "G13": fig_horizon, "G14": lambda: fig_synthetic_types(frame, config),
                    "G15": fig_anomaly_periods, "G16": fig_hane_vs_sebeke, "G17": fig_lead_subtype_examples,
                    "G18": fig_lead_val_test, "G19": fig_lead_subtype_prauc, "G20": fig_lead_curves, "G21": fig_shap,
                    "G22": fig_nn_vs_other, "G23": fig_literature}
        for code in args.only.split(","):
            builders[code.strip()]()
        update_readme_rows()
        return
    print("Diyagramlar")
    for fn in (fig_system_flow, fig_seq2seq, fig_lstm, fig_gru, fig_autoencoder, fig_residual_flow):
        fn()
    print("Veri setleri")
    fig_household_pattern(frame, config)
    fig_sample_series(frame, config)
    fig_split_timeline(config)
    fig_lead_split()
    print("Tahmin")
    fig_forecast_week(frame, config)
    fig_forecast_comparison()
    fig_horizon()
    print("Anomali")
    fig_synthetic_types(frame, config)
    fig_anomaly_periods()
    fig_hane_vs_sebeke()
    print("LEAD")
    fig_lead_subtype_examples()
    fig_lead_val_test()
    fig_lead_subtype_prauc()
    fig_lead_curves()
    fig_shap()
    fig_nn_vs_other()
    fig_literature()
    print("Tablolar")
    tables(frame, config)
    write_readme()
    print(f"Bitti: {len(FIGURES)} görsel, {len(TABLES)} tablo → {FIG_DIR.relative_to(PROJECT_ROOT)}, "
          f"{TAB_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
