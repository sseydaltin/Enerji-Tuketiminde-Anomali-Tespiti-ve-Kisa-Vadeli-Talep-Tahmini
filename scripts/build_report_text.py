"""Final rapor metnini şablondan üretir: sayılar, atıflar, şekil/tablo numaraları betikle doldurulur.

Kullanım: python scripts/build_report_text.py

Girdi : docs/rapor/final_rapor_sablon.md (metin; sayı/atıf yerine yer tutucu)
Çıktı : docs/rapor/final_rapor.md

Neden: Rapor kuralı 1 — "raporda hiçbir sayı elle yazılmaz; her sayı results/ tablolarından ya da
docs/*_sonuclar.md'den betikle alınır ve kaynağı betikte yorum olarak durur". Bu betik her sayıyı kaynağından
okur ve rapora `<!-- kaynak: ... -->` yorumuyla birlikte yazar. Hiçbir model eğitilmez, results/ değiştirilmez.

Yer tutucular (şablonda):
    {{sayi:ad}} / {{sayi_en:ad}}   sayı (Türkçe: ondalık virgül; İngilizce: nokta) + kaynak yorumu
    {{atif:K1,K2}}                 IEEE atıf numaraları; numara ilk geçiş sırasına göre verilir
    {{sekil:G07}}                  "Şekil n" (ilk geçiş sırasına göre numara)
    {{sekil_ekle:G07|Başlık}}      görsel + numaralı alt yazı
    {{tablo:T01}}                  "Tablo n"
    {{tablo_ekle:T01|Başlık}}      docs/rapor/tables/T01_*.md tablosu + numaralı başlık + kaynak yorumu
    {{tablo_ekle:@ad|Başlık}}      şablonun sonundaki "@ad" bloğundaki elle yazılmış (sayısız) tablo
    {{ek_tablo:K}} / {{ek_tablo_ekle:K|Başlık}}  ek tablosu: "Tablo A1" (ana metinden ayrı numara)
    {{kaynakca}}                   atıf yapılan kaynakların IEEE listesi (docs/rapor/kaynakca.md'den)
    <!-- ŞABLON: ... -->           yalnız şablona ait not; üretilen rapora yazılmaz
Atıf yapılan bir kaynak kaynakçada yoksa ya da "çıkarıldı – yıl kuralı" ise betik hata verir.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # yalnız `src` import'u için (diğer betikler gibi)
from src.core.config import PROJECT_ROOT, load_config            # noqa: E402

RAPOR = PROJECT_ROOT / "docs" / "rapor"
RES = PROJECT_ROOT / "results"
TEMPLATE, OUTPUT = RAPOR / "final_rapor_sablon.md", RAPOR / "final_rapor.md"


# --- Biçimlendirme --------------------------------------------------------------------------------
def fmt(value, digits, lang="tr"):
    """Sayı → metin. Tam sayılarda binlik ayıracı (tr: 34.589, en: 34,589); ondalıkta tr virgül, en nokta."""
    if digits == 0:
        text = f"{int(round(value)):,}"
        return text.replace(",", ".") if lang == "tr" else text
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if lang == "tr" else text


# --- Türkçe ek uyumu ------------------------------------------------------------------------------
ONES = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]


def last_word(number_text):
    """Sayının okunuşundaki son sözcük: '34.589' → 'dokuz', '1,25' → 'beş', '3' → 'üç', '100' → 'yüz'."""
    digits = number_text.replace("%", "").replace(".", "")
    part = digits.split(",")[-1].lstrip("0") or "0"             # ondalıkta virgülden sonrası okunur
    v = int(part)
    if v == 0:
        return "sıfır"
    if v % 10:
        return ONES[v % 10]
    if v % 100:
        return TENS[(v % 100) // 10]
    if v % 1000:
        return "yüz"
    return "bin" if v % 1_000_000 else "milyon"


def suffix(number_text, written):
    """Yazılan eki (ör. 'de', 'i', 'si') sayının okunuşuna göre düzeltir: Şekil 3'te, 432'si, %1,25'i."""
    word = last_word(number_text)
    vowel = [c for c in word if c in "aıoueiöü"][-1]
    back = vowel in "aıou"
    four = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[vowel]
    ends_vowel = word[-1] in "aıoueiöü"
    hard = word[-1] in "çfhkpsşt"
    kind = {"de": "loc", "da": "loc", "te": "loc", "ta": "loc", "den": "abl", "dan": "abl", "ten": "abl",
            "tan": "abl", "si": "poss", "sı": "poss", "su": "poss", "sü": "poss", "e": "dat", "a": "dat",
            "ye": "dat", "ya": "dat", "i": "acc", "ı": "acc", "u": "acc", "ü": "acc", "yi": "acc", "yı": "acc",
            "yu": "acc", "yü": "acc", "in": "gen", "ın": "gen", "un": "gen", "ün": "gen", "nin": "gen",
            "dir": "cop", "dır": "cop", "dur": "cop", "dür": "cop", "tir": "cop", "tır": "cop", "tur": "cop",
            "tür": "cop"}[written]
    d = "t" if hard else "d"
    a = "a" if back else "e"
    return {"loc": d + a, "abl": d + a + "n", "dat": ("y" if ends_vowel else "") + a,
            "acc": ("y" if ends_vowel else "") + four, "poss": ("s" if ends_vowel else "") + four,
            "gen": ("n" if ends_vowel else "") + four + "n", "cop": d + four + "r"}[kind]


EK = r"(?:'(dir|dır|dur|dür|tir|tır|tur|tür|de|da|te|ta|den|dan|ten|tan|si|sı|su|sü|ye|ya|yi|yı|yu|yü|nin|in|ın|un|ün|e|a|i|ı|u|ü)\b)?"


# --- Sayılar (her biri kaynağıyla) -----------------------------------------------------------------
def numbers():
    """{ad: (değer, basamak, kaynak)} — rapordaki her sayı buradan gelir."""
    n = {}

    def put(name, value, digits, source):
        n[name] = (float(value), digits, source)

    # Hane tahmin (results/tables/final_forecast_val_vs_test.csv)
    src = "results/tables/final_forecast_val_vs_test.csv"
    f = pd.read_csv(RES / "tables" / "final_forecast_val_vs_test.csv").set_index("group")
    f13 = f.loc["F13-ens (final)"]
    put("f13_test_mae", f13["test_MAE_mean"], 4, src)
    put("f13_test_mae_std", f13["test_MAE_std"], 4, src)
    put("f13_test_sn168", f13["test_vs_SN168_pct"], 1, src)
    put("f13_val_sn168", f13["val_vs_SN168_pct"], 1, src)
    put("f13_test_r2", f13["test_R2_mean"], 3, src)
    put("xgb_test_r2", f.loc["F12-L336 XGBoost", "test_R2_mean"], 3, src)
    put("xgb_test_rmse", f.loc["F12-L336 XGBoost", "test_RMSE_mean"], 3, src)

    # Hane anomali (results/tables/final_anomaly_val_vs_test.csv; ana senaryo, test)
    src = "results/tables/final_anomaly_val_vs_test.csv"
    a = pd.read_csv(RES / "tables" / "final_anomaly_val_vs_test.csv")
    t = a[(a["split"] == "test") & (a["scenario"] == "main")].set_index("method")
    put("a3_test_f1", t.loc["A3-s2s-norm", "event_f1_mean"], 3, src)
    put("a0_test_f1", t.loc["A0", "event_f1_mean"], 3, src)
    put("a3_test_prauc", t.loc["A3-s2s-norm", "pr_auc_mean"], 3, src)
    put("a0_test_prauc", t.loc["A0", "pr_auc_mean"], 3, src)

    # Şebeke (results/eld/tables/hane_vs_sebeke_*.csv)
    src = "results/eld/tables/hane_vs_sebeke_forecast.csv"
    hf = pd.read_csv(RES / "eld" / "tables" / "hane_vs_sebeke_forecast.csv")
    e = hf[(hf["level"] == "b_24h") & (hf["group"] == "F13-ens (final)")].iloc[0]
    put("eld_f13_mape", e["sebeke_MAPE"], 2, src)
    put("eld_f13_r2", e["sebeke_R2"], 3, src)
    put("hane_f13_mape", e["hane_MAPE"], 1, src)
    src = "results/eld/tables/hane_vs_sebeke_anomaly.csv"
    ha = pd.read_csv(RES / "eld" / "tables" / "hane_vs_sebeke_anomaly.csv").set_index("method")
    put("eld_a3_f1", ha.loc["A3-s2s-norm", "sebeke_event_f1_mean"], 3, src)

    # LEAD test (results/lead/tables/test_summary_val_vs_test.csv; 3 seed ortalaması)
    src = "results/lead/tables/test_summary_val_vs_test.csv"
    s = pd.read_csv(RES / "lead" / "tables" / "test_summary_val_vs_test.csv")
    s = s[s["kume"] == "test"]

    def lead(model, fset, dilim, col):
        return s[(s["model"] == model) & (s["set"] == fset) & (s["dilim"] == dilim)][col].iloc[0]

    put("lead_final_roc", lead("L1", "behavior", "genel", "roc_auc"), 3, src)
    put("lead_final_other_prauc", lead("L1", "behavior", "other", "pr_auc"), 3, src)
    put("lead_other_base", lead("L1", "behavior", "other", "taban"), 4, src)

    # Literatür değerleri (bizim sonucumuz değil; kaynağı makale)
    lit = (PROJECT_ROOT / "docs" / "lead_sonuclar.md").read_text(encoding="utf-8").split("## 5.")[1].split("## 6.")[0]
    kaggle = re.search(r"Kaggle LEAD birincisi[^|]*\|\s*(\d+,\d+)", lit).group(1)
    put("lit_kaggle_roc", float(kaggle.replace(",", ".")), 4, "docs/lead_sonuclar.md §5 (Fu vd. 2022 özeti: private leaderboard ROC-AUC)")

    # Hedefler (sonuç DEĞİL; öneri formu §5)
    put("hedef_h2_rmse", 10, 0, "hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H2")
    put("hedef_h3_f1", 0.70, 2, "hedef, sonuç değil: docs/rapor/oneri_formu_v1_sunulan.docx §5 H3")

    # --- Veri setleri ----------------------------------------------------------------------------
    cfg = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    hourly = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["processed_file"])
    src = "data/processed/hourly.parquet (betikle sayıldı)"
    put("hane_saat", len(hourly), 0, src)
    put("hane_doldurulan", hourly["is_imputed"].sum(), 0, src)
    raw = pd.read_csv(PROJECT_ROOT / cfg["paths"]["raw_file"], sep=";", usecols=["Date", "Time", "Global_active_power"],
                      na_values="?", low_memory=False)
    src = "data/raw/household_power_consumption.txt (betikle sayıldı)"
    put("hane_ham_satir", len(raw), 0, src)
    stamps = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
    full = pd.date_range(stamps.min(), stamps.max(), freq="min")
    observed = raw["Global_active_power"].notna().sum()
    put("hane_eksik_dk_yuzde", 100 * (1 - observed / len(full)), 2, src + "; tam dakika ızgarasına göre")

    train = hourly.loc[cfg["split"]["train"]["start"]:f"{cfg['split']['train']['end']} 23:00"]
    y = train["Global_active_power"]
    src = "data/processed/hourly.parquet, yalnız train (betikle hesaplandı)"
    from statsmodels.tsa.stattools import acf
    r = acf(y.to_numpy(), nlags=168, fft=True)                     # standart ACF (EDA ile aynı tanım)
    put("acf_24", r[24], 3, src + ", statsmodels acf")
    put("acf_168", r[168], 3, src + ", statsmodels acf")
    clean = train[train["is_imputed"] == 0]
    wk = clean.index.day_of_week >= 5
    put("hafta_ici_ort", clean.loc[~wk, "Global_active_power"].mean(), 3, src + ", doldurulmamış saatler")
    put("hafta_sonu_ort", clean.loc[wk, "Global_active_power"].mean(), 3, src + ", doldurulmamış saatler")
    parts = clean[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "other_energy"]].sum()
    for col, name in zip(parts.index, ("sub1_pay", "sub2_pay", "sub3_pay", "diger_pay")):
        put(name, 100 * parts[col] / parts.sum(), 1, src + ", alt sayaç enerji payı")
    corr = clean["Global_active_power"].corr(clean["Global_intensity"]) if "Global_intensity" in clean else np.nan
    if not np.isnan(corr):
        put("intensity_corr", corr, 4, src)

    t2 = pd.read_csv(RAPOR / "tables" / "T02_bolme.csv")
    src = "docs/rapor/tables/T02_bolme.csv"
    put("val_pencere", int(str(t2.loc[t2["Küme"] == "val-dev", "Değerlendirilen pencere"].iloc[0]).split()[0]), 0, src)
    put("test_pencere", t2.loc[(t2["Veri"] == "Hane") & (t2["Küme"] == "Test"), "Değerlendirilen pencere"].iloc[0], 0, src)

    eld = pd.read_csv(RES / "eld" / "tables" / "eld_data_report.csv").iloc[0]
    src = "results/eld/tables/eld_data_report.csv"
    put("eld_musteri_toplam", eld["clients_total"], 0, src)
    put("eld_musteri_secilen", eld["clients_selected"], 0, src)
    put("eld_saat", eld["hours"], 0, src)
    put("eld_doldurulan", eld["imputed_hours"], 0, src)
    put("eld_ort_mw", eld["load_mean_kw"] / 1000, 1, src + " (kW → MW)")
    put("eld_dst_gun", len(pd.read_csv(RES / "eld" / "tables" / "eld_dst_fixes.csv")), 0,
        "results/eld/tables/eld_dst_fixes.csv")

    ds = pd.read_csv(RES / "lead" / "tables" / "dataset_summary.csv").set_index("ölçü")["değer"]
    src = "results/lead/tables/dataset_summary.csv"
    put("lead_ham_satir", float(ds["ham satır"]), 0, src)
    put("lead_temiz_satir", float(ds["temiz satır"]), 0, src)
    put("lead_bina", float(ds["bina"]), 0, src)
    put("lead_anomali_yuzde", 100 * float(ds["anomali oranı (temiz, saat)"]), 2, src)
    put("lead_olay", float(ds["anomali olayı"]), 0, src)
    put("lead_tek_saat_yuzde", 100 * float(ds["tek saatlik olay oranı"]), 1, src)
    lcfg = load_config(PROJECT_ROOT / "configs" / "lead.yaml")
    from src.datasets.lead.features import evaluation_labels
    lclean = pd.read_parquet(PROJECT_ROOT / lcfg["paths"]["processed_file"]).sort_values(
        ["building_id", "timestamp"]).reset_index(drop=True)
    sub = evaluation_labels(lclean, lcfg["evaluation"]["frozen_min_run"])["subtype"]
    sub = sub[sub != "normal"].value_counts(normalize=True)
    src = "data/processed/lead_clean.parquet + src/datasets/lead/features.evaluation_labels (betikle)"
    for k in ("gap_edge", "frozen", "other"):
        put(f"lead_pay_{k}", 100 * sub[k], 1, src + ", anomali saatleri içinde pay")
    sites = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "lead" / "building_sites.csv")
    put("lead_site", sites["site_id"].nunique(), 0, "data/raw/lead/building_sites.csv (--stage sites çıktısı)")
    sp = pd.read_csv(RES / "lead" / "tables" / "splits.csv")
    sp = sp[(sp["bolme"] == "bina") & (sp["seed"] == 42)]["parca"].value_counts()
    src = "results/lead/tables/splits.csv (bina bölmesi, seed 42; parça başına bina sayısı betikle sayıldı)"
    for k in ("train", "val", "test"):
        put(f"lead_{k}_bina", sp[k], 0, src)

    # --- Yöntem: tasarım ayarları (sonuç DEĞİL; config ve checkpoint'ten) ---------------------------
    src = "configs/config.yaml"
    put("interp_max", cfg["preprocess"]["interp_max_gap_hours"], 0, src + " preprocess.interp_max_gap_hours")
    put("long_gap_lag", cfg["preprocess"]["long_gap_fill_lag_hours"], 0, src + " preprocess.long_gap_fill_lag_hours")
    put("max_missing_pct", 100 * cfg["preprocess"]["max_missing_ratio_per_hour"], 0, src + " preprocess")
    put("n_takvim", len(cfg["features"]["calendar"]), 0, src + " features.calendar")
    put("n_extra", len(cfg["features"]["extra"]), 0, src + " features.extra")
    put("mape_min_y", cfg["evaluation"]["mape_min_y"], 1, src + " evaluation.mape_min_y")
    fc = cfg["forecast"]
    put("plan_lookback", fc["lookback"], 0, src + " forecast.lookback (plan değeri)")
    put("max_epochs", fc["max_epochs"], 0, src + " forecast.max_epochs")
    put("patience", fc["early_stopping_patience"], 0, src + " forecast.early_stopping_patience")
    put("sched_factor", fc["scheduler_factor"], 1, src + " forecast.scheduler_factor")
    put("sched_patience", fc["scheduler_patience"], 0, src + " forecast.scheduler_patience")
    put("grad_clip", fc["grad_clip"], 1, src + " forecast.grad_clip")
    put("ridge_n_lag", len(fc["ridge"]["lags"]), 0, src + " forecast.ridge.lags")
    put("xgb_n_lag", len(fc["xgboost"]["lags"]), 0, src + " forecast.xgboost.lags")
    put("xgb_max_tree", fc["xgboost"]["n_estimators"], 0, src + " forecast.xgboost.n_estimators")
    put("cnn_channels", fc["cnn"]["channels"], 0, src + " forecast.cnn.channels")
    oc = cfg["optuna"]
    put("optuna_trials", oc["n_trials"], 0, src + " optuna.n_trials")
    put("optuna_folds", oc["cv_folds"], 0, src + " optuna.cv_folds")
    put("optuna_months", oc["cv_months"], 0, src + " optuna.cv_months")
    for m in ("seq2seq", "lstm"):
        tr = pd.read_csv(RES / "tables" / f"optuna_{m}_trials.csv")
        put(f"optuna_{m}_pruned", (tr["state"] == "PRUNED").sum(), 0, f"results/tables/optuna_{m}_trials.csv")
    w = cfg["anomaly"]["residual"]["ensemble"]
    put("w_s2s", w["F10-opt"], 1, src + " anomaly.residual.ensemble (F13-ens ağırlıkları)")
    put("w_lstm", w["F5-opt"], 1, src + " anomaly.residual.ensemble (F13-ens ağırlıkları)")
    grid = pd.read_csv(RES / "tables" / "F13-ens_weight_grid_val.csv")
    put("ens_grid_n", len(grid), 0, "results/tables/F13-ens_weight_grid_val.csv")
    put("ens_xgb_w", float(grid.iloc[0]["weights"].strip("[]").split(",")[2]), 1,
        "results/tables/F13-ens_weight_grid_val.csv (val MAE en düşük satır)")
    ex = pd.read_csv(RES / "experiments.csv")
    put("hane_deney_satir", len(ex), 0, "results/experiments.csv (satır sayısı; Optuna denemeleri dahil)")
    lbs = sorted(ex[ex["exp_id"].str.match(r"^F10-L\d+$")]["lookback"].unique())
    put("lb_min", lbs[0], 0, "results/experiments.csv (F10-L* lookback ızgarası)")
    put("lb_mid", lbs[1], 0, "results/experiments.csv (F10-L* lookback ızgarası)")
    put("lb_max", lbs[-1], 0, "results/experiments.csv (F10-L* lookback ızgarası)")
    for k in ("F10-opt", "F5-opt", "F6-C", "A2"):
        row = ex[ex["exp_id"] == k].iloc[0]
        put(f"sure_{k.replace('-', '_').lower()}", row["train_time_s"], 0, f"results/experiments.csv ({k}, train_time_s)")

    import torch
    for k in ("F10-opt", "F5-opt", "F6-C", "A2", "F4-torch-128x64-fut"):
        ck = torch.load(PROJECT_ROOT / "models" / f"{k}_best.pt", map_location="cpu")
        name = k.split("-torch")[0].replace("-", "_").lower()
        put(f"param_{name}", sum(v.numel() for v in ck["state_dict"].values()), 0,
            f"models/{k}_best.pt (state_dict parametre sayısı, betikle)")
        if "forecast" in ck:
            put(f"lookback_{name}", ck["forecast"]["lookback"], 0, f"models/{k}_best.pt (forecast.lookback)")
            put(f"nfeat_{name}", len(ck["features"]), 0, f"models/{k}_best.pt (features)")
            put(f"hidden_{name}", ck["forecast"]["hidden"], 0, f"models/{k}_best.pt (forecast.hidden)")
            put(f"layers_{name}", ck["forecast"]["layers"], 0, f"models/{k}_best.pt (forecast.layers)")
            put("horizon", ck["forecast"]["horizon"], 0, f"models/{k}_best.pt (forecast.horizon)")
    ae = cfg["anomaly"]["ae"]
    put("ae_window", ae["window"], 0, src + " anomaly.ae.window")
    put("ae_hidden", ae["hidden"], 0, src + " anomaly.ae.hidden")
    put("ae_latent", ae["latent"], 0, src + " anomaly.ae.latent")
    # A2 eğitim döngüsü (src/pipelines/train_autoencoder.py): erken durdurma ölçütü val yeniden yapılandırma kaybı
    put("ae_max_epochs", ae["max_epochs"], 0, src + " anomaly.ae.max_epochs")
    put("ae_patience", ae["early_stopping_patience"], 0, src + " anomaly.ae.early_stopping_patience")
    put("z_window", cfg["anomaly"]["zscore_window"], 0, src + " anomaly.zscore_window")
    put("z_days", cfg["anomaly"]["zscore_window"] // 24, 0, src + " anomaly.zscore_window / 24")
    put("z_min_std", cfg["anomaly"]["zscore_min_std"], 2, src + " anomaly.zscore_min_std")
    put("if_trees", cfg["anomaly"]["isolation_forest"]["n_estimators"], 0, src + " anomaly.isolation_forest")
    put("if_samples", cfg["anomaly"]["isolation_forest"]["max_samples"], 0, src + " anomaly.isolation_forest")
    inj = cfg["injection"]
    put("inj_target", 100 * inj["target_ratio"], 1, src + " injection.target_ratio")
    put("inj_max", 100 * inj["max_ratio"], 0, src + " injection.max_ratio")
    seeds = cfg["protocol"]["scenarios"]["main"]["seeds"]
    put("seed_val_dev", len(seeds["val_dev"]), 0, src + " protocol.scenarios.main.seeds")
    put("seed_val_hold", len(seeds["val_hold"]), 0, src + " protocol.scenarios.main.seeds")
    put("seed_test", len(seeds["test"]), 0, src + " protocol.scenarios.main.seeds")
    put("noise_k", cfg["protocol"]["noise_se_multiplier"], 0, src + " protocol.noise_se_multiplier")
    tq = cfg["protocol"]["threshold_quantiles"]
    put("thr_grid_n", tq["n"], 0, src + " protocol.threshold_quantiles")
    sel = pd.read_csv(RES / "tables" / "anomaly_protocol_selection.csv").set_index("method")
    src = "results/tables/anomaly_protocol_selection.csv"
    put("a3_esik", sel.loc["A3-s2s-norm", "threshold"], 3, src)
    put("a3_w", sel.loc["A3-s2s-norm", "smooth"], 0, src)
    put("a0_esik", sel.loc["A0", "threshold"], 3, src)

    src = "configs/lead.yaml"
    put("lead_window", lcfg["deep"]["window"], 0, src + " deep.window")
    put("lead_nn_trials", lcfg["deep"]["optuna_trials"], 0, src + " deep.optuna_trials")
    put("lead_lgb_trials", lcfg["lightgbm"]["optuna_trials"], 0, src + " lightgbm.optuna_trials")
    put("lead_neg_pct", 100 * lcfg["budget"]["negative_fraction"], 0, src + " budget.negative_fraction")
    put("lead_cv_folds", lcfg["budget"]["cv_folds"], 0, src + " budget.cv_folds")
    put("lead_resid_hours", lcfg["a3"]["residual_scale_hours"], 0, src + " a3.residual_scale_hours")
    put("lead_seed_n", len(lcfg["split"]["seeds"]), 0, src + " split.seeds")
    # LEAD GRU (L2, L2-FE) son eğitimi: src/pipelines/lead_models.py train_classifier (ReduceLROnPlateau yok)
    put("lead_max_epochs", lcfg["deep"]["max_epochs"], 0, src + " deep.max_epochs")
    put("lead_patience", lcfg["deep"]["patience"], 0, src + " deep.patience")
    put("lead_grad_clip", lcfg["deep"]["grad_clip"], 1, src + " deep.grad_clip")
    code_text = (PROJECT_ROOT / "src" / "pipelines" / "lead_models.py").read_text(encoding="utf-8")
    body = code_text.split("def train_classifier", 1)[1].split("\ndef ", 1)[0]
    put("lead_wd", float(re.search(r"weight_decay=([0-9.eE-]+)", body).group(1)), 5,
        "src/pipelines/lead_models.py train_classifier (Adam weight_decay, sabit; betikle okundu)")
    put("lead_deney_satir", len(pd.read_csv(RES / "lead" / "experiments.csv")), 0, "results/lead/experiments.csv (satır sayısı)")

    results_numbers(put, cfg, hourly)
    return n


def key(*parts):
    """Anahtar parçalarını yer tutucu adına çevirir: ('F13-ens (final)', 'test') → 'f13_ens_final_test'."""
    return re.sub(r"[^0-9a-z]+", "_", "_".join(str(p) for p in parts).lower()).strip("_")


def code(group):
    """Tablo grup adından kısa model kodu: 'F13-ens (final)' → 'f13', 'F3-cal Ridge' → 'f3'."""
    return group.split()[0].split("-")[0].lower()


def results_numbers(put, cfg, hourly):
    """Sonuç bölümlerinin sayıları (6–9. bölümler): yalnız results/ tablolarından ve data/'dan betikle."""
    # Hane tahmini: bütün modeller, val ve test (anahtar: fc_<kod>_<ölçü>)
    src = "results/tables/final_forecast_val_vs_test.csv"
    f = pd.read_csv(RES / "tables" / "final_forecast_val_vs_test.csv")
    cols = {"val_MAE_mean": ("val_mae", 3), "test_MAE_mean": ("test_mae", 3), "test_MAE_std": ("test_mae_std", 3),
            "val_RMSE_mean": ("val_rmse", 3), "test_RMSE_mean": ("test_rmse", 3), "val_R2_mean": ("val_r2", 3),
            "test_R2_mean": ("test_r2", 3), "val_vs_SN168_pct": ("val_sn", 1), "test_vs_SN168_pct": ("test_sn", 1)}
    for _, row in f.iterrows():
        for col, (name, d) in cols.items():
            if pd.notna(row[col]):
                put(key("fc", code(row["group"]), name), row[col], d, src)
    sn168, f13 = f.set_index("group").loc["F2 Seasonal Naive 168"], f.set_index("group").loc["F13-ens (final)"]
    put("h2_rmse_kazanc", 100 * (1 - f13["test_RMSE_mean"] / sn168["test_RMSE_mean"]), 1,
        src + " (1 − F13-ens test RMSE / SN168 test RMSE, betikle)")
    sn24 = f.set_index("group").loc["F1 Seasonal Naive 24"]
    put("f13_vs_sn24", 100 * (1 - f13["test_MAE_mean"] / sn24["test_MAE_mean"]), 1,
        src + " (1 − F13-ens test MAE / SN24 test MAE, betikle)")

    # Üç seviye (test: bütün modeller; val: F13-ens ve üyeleri)
    for fname, kume, col in (("forecast_levels_test.csv", "test", "group"), ("forecast_levels_val.csv", "val", "model")):
        src = f"results/tables/{fname}"
        lv = pd.read_csv(RES / "tables" / fname)
        for _, row in lv.iterrows():
            d = 2 if row["level"] == "c_daily" else 3
            put(key("lv", kume, code(row[col]), row["level"], "mae"), row["MAE_mean"], d, src)
            put(key("lv", kume, code(row[col]), row["level"], "r2"), row["R2_mean"], 3, src)
            put(key("lv", kume, code(row[col]), row["level"], "mape"), row["MAPE*_mean"], 1, src)
            if pd.notna(row["MAE_std"]):
                put(key("lv", kume, code(row[col]), row["level"], "mae_std"), row["MAE_std"], d, src)

    # Hane anomali: dönem × senaryo × yöntem (anahtar: an_<dönem>_<senaryo>_<yöntem>_<ölçü>)
    src = "results/tables/final_anomaly_val_vs_test.csv"
    a = pd.read_csv(RES / "tables" / "final_anomaly_val_vs_test.csv")
    for _, row in a.iterrows():
        for col, name, d in (("event_f1_mean", "f1", 3), ("event_f1_std", "f1_std", 3), ("event_recall_mean", "r", 2),
                             ("event_precision_mean", "p", 2), ("pr_auc_mean", "prauc", 3), ("roc_auc_mean", "rocauc", 3),
                             ("n_events_mean", "olay", 1)):
            put(key("an", row["split"], row["scenario"], row["method"], name), row[col], d, src)
    for fname in ("anomaly_protocol_val.csv", "anomaly_protocol_test.csv"):
        src = f"results/tables/{fname}"
        t = pd.read_csv(RES / "tables" / fname)
        for _, row in t[t["scenario"] == "main"].iterrows():
            for typ in ("spike", "drop", "level_shift", "pattern"):
                put(key("at", row["split"], row["method"], typ), row[f"event_recall_{typ}_mean"], 2, src)
    src = "results/tables/anomaly_protocol_test_paired_vs_A0.csv"
    p = pd.read_csv(RES / "tables" / "anomaly_protocol_test_paired_vs_A0.csv")
    for _, row in p.iterrows():
        for col, name, d in (("event_f1_diff_mean", "f1", 3), ("event_f1_diff_std", "f1_std", 3),
                             ("event_f1_n_positive", "f1_n", 0), ("pr_auc_diff_mean", "prauc", 3),
                             ("pr_auc_n_positive", "prauc_n", 0)):
            put(key("pv", row["scenario"], row["method"], name), row[col], d, src)
    top = pd.read_csv(RES / "tables" / "anomaly_test_top_events_clean.csv")
    put("top_blok", len(top), 0, "results/tables/anomaly_test_top_events_clean.csv (satır sayısı)")
    put("top_persembe", (top["weekday"] == "Thursday").sum(), 0, "results/tables/anomaly_test_top_events_clean.csv (Perşembe blokları)")
    # Perşembe bloklarından yalnız gece yarısı (00:00) başlayanlar: 07-01, 07-15, 07-22; 11-04 10:00 sabah tepesidir.
    start = pd.to_datetime(top["start"])
    put("top_persembe_gece", ((top["weekday"] == "Thursday") & (start.dt.hour == 0)).sum(), 0,
        "results/tables/anomaly_test_top_events_clean.csv (Perşembe 00:00'da başlayan bloklar, betikle)")
    a6 = pd.read_csv(RES / "tables" / "a6_val_summary.csv")
    src = "results/tables/a6_val_summary.csv (test sonrası geliştirme; test kümesinde çalıştırılmadı)"
    for _, row in a6.iterrows():
        put(key("a6", row["split"], row["method"], "f1"), row["event_f1_mean"], 3, src)
        put(key("a6", row["split"], row["method"], "drop"), row["event_recall_drop_mean"], 2, src)
        put(key("a6", row["split"], row["method"], "spike"), row["event_recall_spike_mean"], 2, src)

    # Dönemlerin tüketim düzeyi (mevsim farkı; data/'dan betikle, doldurulmamış saatler)
    src = "data/processed/hourly.parquet (doldurulmamış saatler, betikle)"
    clean = hourly[hourly["is_imputed"] == 0]["Global_active_power"]
    for name in ("val_dev", "val_hold", "test"):
        part = clean.loc[cfg["split"][name]["start"]:f"{cfg['split'][name]['end']} 23:00"]
        put(key("donem", name, "ort"), part.mean(), 2, src)
        put(key("donem", name, "std"), part.std(), 2, src)
        put(key("donem", name, "gunduz"), part[(part.index.hour >= 8) & (part.index.hour <= 20)].mean(), 2,
            src + ", 08–20 saatleri")

    # Hane ve şebeke (anahtar: hs_<seviye>_<kod>_<hane|sebeke>_<ölçü>)
    src = "results/eld/tables/hane_vs_sebeke_forecast.csv"
    hf = pd.read_csv(RES / "eld" / "tables" / "hane_vs_sebeke_forecast.csv")
    for _, row in hf.iterrows():
        for side in ("hane", "sebeke"):
            put(key("hs", row["level"], code(row["group"]), side, "mape"), row[f"{side}_MAPE"], 2 if side == "sebeke" else 1, src)
            put(key("hs", row["level"], code(row["group"]), side, "r2"), row[f"{side}_R2"], 3, src)
            put(key("hs", row["level"], code(row["group"]), side, "sn"), row[f"{side}_vs_SN168_pct"], 1, src)
    src = "results/eld/tables/hane_vs_sebeke_anomaly.csv"
    ha = pd.read_csv(RES / "eld" / "tables" / "hane_vs_sebeke_anomaly.csv")
    for _, row in ha.iterrows():
        for side in ("hane", "sebeke"):
            for col, name, d in (("event_f1_mean", "f1", 3), ("event_f1_std", "f1_std", 3), ("pr_auc_mean", "prauc", 3),
                                 ("event_recall_mean", "r", 2), ("event_precision_mean", "p", 2), ("smooth", "w", 0)):
                put(key("hsa", row["method"], side, name), row[f"{side}_{col}"], d, src)
    src = "results/eld/tables/anomaly_test_paired_vs_A0.csv"
    ep = pd.read_csv(RES / "eld" / "tables" / "anomaly_test_paired_vs_A0.csv")
    for _, row in ep.iterrows():
        put(key("epv", row["method"], "f1"), row["event_f1_diff_mean"], 3, src)
        put(key("epv", row["method"], "f1_std"), row["event_f1_diff_std"], 3, src)
        put(key("epv", row["method"], "f1_n"), row["event_f1_n_positive"], 0, src)
    src = "results/eld/tables/forecast_levels_val.csv"
    ev = pd.read_csv(RES / "eld" / "tables" / "forecast_levels_val.csv").set_index(["group", "level"])
    put("eld_f13_val_mape", ev.loc[("F13-ens (final)", "b_24h"), "MAPE*_mean"], 2, src)

    # LEAD: kume × model × set × dilim (anahtar: ld_<küme>_<model>_<set>_<dilim>_<ölçü>)
    src = "results/lead/tables/test_summary_val_vs_test.csv"
    s = pd.read_csv(RES / "lead" / "tables" / "test_summary_val_vs_test.csv")
    for _, row in s.iterrows():
        base = ("ld", row["kume"], row["model"], row["set"], row["dilim"])
        for col, d in (("roc_auc", 3), ("pr_auc", 3), ("f1", 3), ("event_recall", 3), ("recall", 3), ("precision", 3),
                       ("roc_auc_std", 3), ("pr_auc_std", 3)):
            put(key(*base, col), row[col], d, src)
        put(key(*base, "taban"), row["taban"], 4, src)
    src = "results/lead/tables/test_split_composition.csv (3 seed ortalaması betikle)"
    comp = pd.read_csv(RES / "lead" / "tables" / "test_split_composition.csv")
    for parca, grp in comp.groupby("parca"):
        for col in ("frozen_pay", "other_pay", "paylasilan_olay_pay", "other_taban"):
            put(key("comp", parca, col), grp[col].mean(), 4 if col == "other_taban" else 3, src)
    put("comp_ilk3_min", 100 * comp[comp["parca"] != "train"]["other_ilk3_bina_pay"].min(), 0,
        "results/lead/tables/test_split_composition.csv (val ve test parçaları)")
    put("comp_ilk3_max", 100 * comp[comp["parca"] != "train"]["other_ilk3_bina_pay"].max(), 0,
        "results/lead/tables/test_split_composition.csv (val ve test parçaları)")
    src = "results/lead/tables/test_building_f1.csv (3 seed birleşik, medyan)"
    bf = pd.read_csv(RES / "lead" / "tables" / "test_building_f1.csv")
    for (m, st), grp in bf.groupby(["model", "set"]):
        put(key("bf", m, st), grp["f1"].median(), 3, src)
    import json
    vr = pd.read_csv(RES / "lead" / "tables" / "val_results.csv")
    l5 = vr[(vr["model"] == "L5-FE") & (vr["set"] == "full") & (vr["bolme"] == "bina") & (vr["dilim"] == "genel")]
    w_l1 = l5["extra"].map(lambda x: json.loads(x)["w_L1"])
    put("lead_l5_seed_w1", (w_l1 == 1.0).sum(), 0, "results/lead/tables/val_results.csv (L5-FE full, w_L1 = 1,0 olan seed sayısı)")
    # §18.2 adım 2: referansa (C1'de genel PR-AUC'si en yüksek model) göre seed başına eşleştirilmiş fark
    sel = pd.read_csv(RES / "lead" / "tables" / "val_selection_v2.csv")
    src = "results/lead/tables/val_selection_v2.csv"
    for _, row in sel.iterrows():
        put(key("sel", row["model"], row["set"], "genel"), row["genel_pr_auc"], 3, src)
        put(key("sel", row["model"], row["set"], "fark"), row["genel_fark"], 3, src)
        put(key("sel", row["model"], row["set"], "2se"), row["genel_2se"], 3, src)
    gen = vr[(vr["bolme"] == "bina") & (vr["dilim"] == "genel")].pivot_table(index="seed", columns=["model", "set"],
                                                                         values="pr_auc")
    ref = gen[("L5-FE", "full")]
    src = "results/lead/tables/val_results.csv (genel PR-AUC, seed başına L5-FE full'e göre fark, betikle)"
    for m in gen.columns:                                           # Ek A tablosundaki bütün modeller
        d = gen[m] - ref
        put(key("seedfark", *m, "min"), d.min(), 3, src)
        put(key("seedfark", *m, "max"), d.max(), 3, src)
    l1 = s[(s["kume"] == "test") & (s["model"] == "L1") & (s["set"] == "behavior") & (s["dilim"] == "other")].iloc[0]
    put("l1_other_kat", l1["pr_auc"] / l1["taban"], 0, "results/lead/tables/test_summary_val_vs_test.csv (PR-AUC / taban, betikle)")
    sh = pd.read_csv(RES / "lead" / "tables" / "fe_shap_slices.csv")
    sh = sh[sh["dilim"] == "other"]
    src = "results/lead/tables/fe_shap_slices.csv (other dilimi, seed sayısı)"
    put("shap_l4semi_ilk", ((sh["sira"] == 1) & (sh["oznitelik"] == "l4semi_score")).sum(), 0, src)
    put("shap_profile_ilk3", ((sh["sira"] <= 3) & (sh["oznitelik"] == "profile_z")).sum(), 0, src)

    # Literatür değerleri (bizim sonucumuz değil; kaynağı makale, değerler lead_sonuclar.md §5 tablosundan)
    lit = (PROJECT_ROOT / "docs" / "lead_sonuclar.md").read_text(encoding="utf-8").split("## 5.")[1].split("## 6.")[0]
    src = "docs/lead_sonuclar.md §5 (literatür değeri)"
    put("lit_tech_roc", float(re.search(r"\|\s*(0,95\d)\s*\|", lit).group(1).replace(",", ".")), 3, src + "; Buaprakhong vd. 2026")
    pyod = re.search(r"nokta F1 ≈ (\d,\d+)–(\d,\d+)", lit)
    put("lit_pyod_lo", float(pyod.group(1).replace(",", ".")), 2, src + "; Gulati ve Arjunan 2022, PyOD")
    put("lit_pyod_hi", float(pyod.group(2).replace(",", ".")), 2, src + "; Gulati ve Arjunan 2022, PyOD")


# --- Şablon işleme --------------------------------------------------------------------------------
def bibliography():
    """kaynakca.md → {anahtar: IEEE künyesi} (yalnız kaynakçaya alınanlar) ve çıkarılan anahtarlar kümesi."""
    text = (RAPOR / "kaynakca.md").read_text(encoding="utf-8")
    main_part = text.split("## Doğrulanamayanlar")[0]
    entries = {m.group(2): m.group(1) for m in re.finditer(r"^\[\d+\] (.+?) <!-- (\w+) -->", main_part, re.M)}
    removed = set(re.findall(r"^\| (\w+) \|[^\n]*çıkarıldı", text, re.M))
    return entries, removed


def render(template, nums):
    """Yer tutucuları sırayla doldurur; atıf/şekil/tablo numaralarını ilk geçiş sırasına göre verir."""
    entries, removed = bibliography()
    cites, figs, tabs, ek_tabs = {}, {}, {}, {}
    blocks = dict(re.findall(r"^@(\w+)\n(.*?)\n@son", template, re.M | re.S))
    template = re.sub(r"^@\w+\n.*?\n@son\n?", "", template, flags=re.M | re.S)
    # Yalnız şablona ait notlar ("<!-- ŞABLON: ... -->") üretilen rapora taşınmaz.
    template = re.sub(r"<!-- ŞABLON:.*?-->\n?", "", template, flags=re.S)

    def number(store, key):
        return store.setdefault(key, len(store) + 1)

    def sayi(m, lang):
        value, digits, source = nums[m.group(1)]
        text = fmt(value, digits, lang)
        ek = f"'{suffix(text, m.group(2))}" if len(m.groups()) > 1 and m.group(2) else ""
        return f"{text}{ek}<!-- kaynak: {source} -->"

    def ref(kind, store, m):
        n = number(store, m.group(1))
        ek = f"'{suffix(str(n), m.group(2))}" if len(m.groups()) > 1 and m.group(2) else ""
        return f"{kind} {n}{ek}"

    def atif(m):
        out = []
        for key in [k.strip() for k in m.group(1).split(",")]:
            if key in removed or key not in entries:
                raise SystemExit(f"Atıf yapılamaz: {key} (kaynakçada yok ya da yıl kuralıyla çıkarıldı)")
            out.append(f"[{number(cites, key)}]")
        return ", ".join(out)

    def atif_ek(m):
        """Tek kaynaklı atıf + ek: {{atif:YN04}}'te → [16]'da (ek, numaranın okunuşuna göre)."""
        text = atif(m)
        n = text.strip("[]")
        return text + (f"'{suffix(n, m.group(2))}" if m.group(2) else "")

    def sekil_ekle(m):
        key, caption = m.group(1), m.group(2)
        k = number(figs, key)
        name = next((RAPOR / "figures").glob(f"{key}_*.png")).name
        return f"![Şekil {k}](figures/{name})\n\n**Şekil {k}.** {caption}<!-- görsel: docs/rapor/figures/{name} -->"

    def tablo_ekle(m, store=None, prefix=""):
        key, caption = m.group(1), m.group(2)
        k = prefix + str(number(tabs if store is None else store, key))
        if key.startswith("@"):
            # Elle yazılmış tablo: içindeki yer tutucular da doldurulur (her sayı kendi kaynak yorumuyla).
            body = pattern.sub(dispatch, blocks[key[1:]].strip())
            source = "metin tablosu; sayılar hücre içi kaynak yorumlarıyla"
        else:
            md_path = next((RAPOR / "tables").glob(f"{key}_*.md"))
            lines = md_path.read_text(encoding="utf-8").splitlines()
            body = "\n".join(line for line in lines if line.startswith("|"))
            source = f"docs/rapor/tables/{md_path.name}"
        return f"**Tablo {k}.** {caption}\n\n{body}\n<!-- kaynak: {source} -->"

    def ek_ref(m):
        """Ek tablosuna gönderme: 'Tablo A1' (ekler ana metinden ayrı numaralanır)."""
        n = number(ek_tabs, m.group(1))
        ek = f"'{suffix(str(n), m.group(2))}" if m.group(2) else ""
        return f"Tablo A{n}{ek}"

    rules = [(r"\{\{sayi:(\w+)\}\}" + EK, lambda m: sayi(m, "tr")), (r"\{\{sayi_en:(\w+)\}\}", lambda m: sayi(m, "en")),
             (r"\{\{sekil_ekle:(\w+)\|([^}]*)\}\}", sekil_ekle), (r"\{\{tablo_ekle:(@?\w+)\|([^}]*)\}\}", tablo_ekle),
             (r"\{\{ek_tablo_ekle:(@?\w+)\|([^}]*)\}\}", lambda m: tablo_ekle(m, ek_tabs, "A")),
             (r"\{\{ek_tablo:(@?\w+)\}\}" + EK, ek_ref),
             (r"\{\{atif:(\w+)\}\}" + EK, atif_ek), (r"\{\{atif:([\w,\s]+)\}\}", atif), (r"\{\{sekil:(\w+)\}\}" + EK, lambda m: ref("Şekil", figs, m)),
             (r"\{\{tablo:(@?\w+)\}\}" + EK, lambda m: ref("Tablo", tabs, m))]
    pattern = re.compile("|".join(f"(?:{p})" for p, _ in rules))

    def dispatch(m):
        text = m.group(0)
        for p, fn in rules:                                         # metindeki sırayla işle (numaralar doğru olsun)
            mm = re.fullmatch(p, text)
            if mm:
                return fn(mm)
        return text

    out = pattern.sub(dispatch, template)
    refs = "\n".join(f"[{i}] {entries[k]}" for k, i in sorted(cites.items(), key=lambda kv: kv[1]))
    out = out.replace("{{kaynakca}}", refs).rstrip() + "\n"          # dosya sonunda boş satır kalmasın
    leftover = re.findall(r"\{\{[^}]*\}\}", out)
    if leftover:
        raise SystemExit(f"Doldurulmamış yer tutucu: {leftover[:5]}")
    return out, cites, figs, tabs


def main():
    """Şablonu doldurur ve final_rapor.md'yi yazar."""
    nums = numbers()
    out, cites, figs, tabs = render(TEMPLATE.read_text(encoding="utf-8"), nums)
    OUTPUT.write_text(out, encoding="utf-8")
    print(f"{OUTPUT.relative_to(PROJECT_ROOT)}: {len(cites)} atıf, {len(figs)} şekil, {len(tabs)} tablo, "
          f"{out.count('<!-- kaynak:')} kaynak yorumu")


if __name__ == "__main__":
    main()
