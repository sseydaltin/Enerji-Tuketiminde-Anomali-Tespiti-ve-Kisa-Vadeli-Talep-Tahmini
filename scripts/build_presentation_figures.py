"""Sunuma özel, sade görseller (docs/sunum/figures/): rapordaki G01, G04, G18'in daha az yazılı sürümleri.

Kullanım: python scripts/build_presentation_figures.py

Neden: Rapordaki diyagramlar sayfa genişliği için yoğun hazırlandı; slaytta yazıları okunmuyor. Bu betik aynı
içeriğin özünü büyük yazıyla çizer. Rapordaki görsellere (docs/rapor/figures/) dokunmaz.
Kurallar build_report_assets.py ile aynı: yalnız results/, configs/ ve model kayıtları OKUNUR; model eğitilmez.
Boyutlar checkpoint ve config'ten, PR-AUC değerleri results/lead/tables/test_summary_val_vs_test.csv'den gelir.
Renkler rapordaki rol renkleridir (build_report_assets.py'den alınır).
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import build_report_assets as A               # aynı klasördeki rapor görsel betiği: renkler, yardımcılar, kaynaklar

OUT = A.PROJECT_ROOT / "docs" / "sunum" / "figures"
FONT = 15                                     # kutu yazısı (pt); slaytta okunur boyut


def chain(ax, boxes, fontsize=FONT):
    """Soldan sağa kutu zinciri: boxes = [(metin, renk)]; metin kutunun ortasında, tek blok."""
    n, gap = len(boxes), 0.06
    width = (1 - gap * (n - 1)) / n
    for i, (text, color) in enumerate(boxes):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, 0.08), width, 0.84, boxstyle="round,pad=0.004,rounding_size=0.03",
                                    linewidth=1.8, edgecolor=color, facecolor=color + "1F"))
        ax.text(x + width / 2, 0.5, text, ha="center", va="center", fontsize=fontsize, color=A.INK, linespacing=1.35)
        if i < n - 1:
            ax.annotate("", xy=(x + width + gap - 0.006, 0.5), xytext=(x + width + 0.006, 0.5),
                        arrowprops=dict(arrowstyle="-|>", color=A.MUTED, lw=2))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1)
    ax.axis("off")


def save(fig, name):
    """PNG'yi 200 dpi kaydeder (slayt için yeterli)."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.png")


def system_flow():
    """S01 — sade sistem akışı: her veri seti için veri → bölme → model → çıktı (sayı içermez)."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.4))
    rows = [("Hane (tek ev)", [("Saatlik\ntüketim", A.ACTUAL), ("Kronolojik\nbölme", A.MUTED),
                               ("Seq2Seq\n+ LSTM", A.ROLE_COLOR["final"]), ("Tahmin\n+ alarm", A.ANOMALY)]),
            ("Şebeke (müşteri toplamı)", [("Saatlik\nyük", A.ACTUAL), ("Kronolojik\nbölme", A.MUTED),
                                          ("Aynı\nmodeller", A.ROLE_COLOR["final"]), ("Hane ile\nkıyas", A.MUTED)]),
            ("LEAD (gerçek etiket)", [("Bina\nokumaları", A.ACTUAL), ("Bina\nbazında bölme", A.MUTED),
                                      ("LightGBM\n(final)", A.ROLE_COLOR["final"]), ("Alt türlere\ngöre", A.MUTED)])]
    for ax, (title, boxes) in zip(axes, rows):
        chain(ax, boxes, fontsize=14)
        ax.set_title(title, loc="left", fontsize=16, fontweight="bold", color=A.INK, pad=4)
    fig.subplots_adjust(hspace=0.35)
    save(fig, "S01_sistem_akisi")


def gru():
    """S04 — sade GRU mimarileri (hane tahmini ve LEAD sınıflandırıcı), boyutlar checkpoint/config'ten.

    Hane: models/F6-C_best.pt (forecast sözlüğü, state_dict). LEAD: configs/lead.yaml deep.window.
    """
    ck = A.load_checkpoint("F6-C")
    st, fc = ck["state_dict"], ck["forecast"]
    L, Hz, F = fc["lookback"], fc["horizon"], len(ck["features"])
    H, K = st["gru.weight_hh_l0"].shape[1], A.n_layers(st, "gru")
    W = A.load_config(A.PROJECT_ROOT / "configs" / "lead.yaml")["deep"]["window"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.6))
    chain(axes[0], [(f"Girdi\n[B, {L}, {F}]", A.ACTUAL), (f"GRU\n{K} katman × {H}", A.ROLE_COLOR["neural"]),
                    ("Son gizli\ndurum → Linear", A.MUTED), (f"Çıktı\n[B, {Hz}] kW", A.ACTUAL)])
    axes[0].set_title(f"Hane: {L} saat → {Hz} saat tahmin", loc="left", fontsize=16, fontweight="bold", pad=4)
    chain(axes[1], [(f"Son {W} saat\n[B, {W}, C]", A.ACTUAL), ("+ göreli\nkanal", A.MUTED),
                    ("GRU", A.ROLE_COLOR["neural"]), ("σ → anomali\nolasılığı", A.ACTUAL)])
    axes[1].set_title("LEAD: t saati anomali mi?", loc="left", fontsize=16, fontweight="bold", pad=4)
    fig.subplots_adjust(hspace=0.45)
    save(fig, "S04_gru")


SHOW = [("L1", "behavior"), ("L1-FE", "full"), ("L2-FE", "full"), ("L5-FE", "full"), ("L4", "-"), ("L0-R3", "-")]
SHORT = {("L1", "behavior"): "LightGBM (final)", ("L1-FE", "full"): "LightGBM + öznitelik",
         ("L2-FE", "full"): "GRU + öznitelik", ("L5-FE", "full"): "LightGBM+GRU", ("L4", "-"): "Seq2Seq artığı",
         ("L0-R3", "-"): "Kural (R3)"}


def lead_val_test():
    """S18 — sade LEAD val → test: seçili 6 model, davranışsal ve genel PR-AUC (boş = val, dolu = test).

    Kaynak: results/lead/tables/test_summary_val_vs_test.csv (3 seed ortalaması).
    """
    s = A.lead_summary()
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    for ax, dilim, title in zip(axes, ("other", "genel"), ("Davranışsal PR-AUC", "Genel PR-AUC")):
        for i, key in enumerate(SHOW):
            part = s[(s["model"] == key[0]) & (s["set"] == key[1]) & (s["dilim"] == dilim)].set_index("kume")
            v, t = part.loc["val", "pr_auc"], part.loc["test", "pr_auc"]
            role = A.LEAD_ROLE.get(key[0], "naive")
            color = A.ROLE_COLOR[role]
            ax.annotate("", xy=(t, i), xytext=(v, i), arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
            ax.plot(v, i, marker=A.ROLE_MARKER[role], mfc="white", mec=color, mew=2, ms=10, ls="")
            ax.plot(t, i, marker=A.ROLE_MARKER[role], color=color, ms=10, ls="")
        base = s[(s["dilim"] == dilim) & (s["kume"] == "test")]["taban"].mean()
        ax.axvline(base, color=A.MUTED, ls=":", lw=1.5)
        ax.set_title(title, loc="left", fontsize=16, fontweight="bold")
        ax.tick_params(labelsize=13)
        A.tr_axis(ax, "x")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(SHOW)), [SHORT[k] for k in SHOW], fontsize=14)
    axes[0].invert_yaxis()
    roles = [plt.Line2D([], [], marker=A.ROLE_MARKER[r], color=A.ROLE_COLOR[r], ls="", ms=10, label=label)
             for r, label in (("final", "final"), ("classic", "ağaç"), ("neural", "sinir ağı"), ("naive", "kural"))]
    handles = roles + [plt.Line2D([], [], marker="o", mfc="white", mec=A.INK, mew=2, ls="", ms=10, label="boş: val"),
                       plt.Line2D([], [], marker="o", color=A.INK, ls="", ms=10, label="dolu: test"),
                       plt.Line2D([], [], color=A.MUTED, ls=":", lw=1.5, label="taban")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=12, bbox_to_anchor=(0.55, 0.0),
               handletextpad=0.3, columnspacing=1.0)
    fig.subplots_adjust(wspace=0.08, bottom=0.2)
    save(fig, "S18_lead_val_test")


if __name__ == "__main__":
    system_flow()
    gru()
    lead_val_test()
