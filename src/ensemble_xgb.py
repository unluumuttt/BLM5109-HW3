"""
Yörünge tabanlı XGBoost güven ağırlıklandırmasıyla ensemble.

Kullanım (04_ensemble.ipynb):
    import ensemble_xgb as E
    V, T, S = E.calistir(ana)                                   # base + SFT + DPO
    V, T, S = E.calistir(ana, uye={"sft": "q4_310", "dpo": "dpo50"})   # bir üyeyi çıkararak

Fikir
  Her üye (model) val ve testteki her soruyu 4 kez çözer → soru başına 3 × 4 = 12 iz.
  Her iz için öznitelikler çıkarılır; XGBoost "bu iz doğru mu?" sorusunu val'de öğrenir.
  Oylamada her cevabın puanı = o cevabı veren izlerin P(doğru) toplamıdır.

Değerlendirme protokolü
  - Val: GroupKFold(5), aynı sorunun 12 izi hep aynı katmanda → katman dışı (OOF) tahmin.
  - Test: model val'in tamamıyla bir kez eğitilir, teste bir kez uygulanır. Test hiçbir seçimde kullanılmaz.
  - Ana yöntem val doğruluğuna göre seçilir (XGB-B, val 0,820).

Girdi dosyaları ({out}/): {önek}_{val|test}_n4_pNN.csv ve _ozn.pkl (Degerlendirici.parcali_coz çıktısı).
Çıktılar ({rapor}/): ensemble_sonuclar.csv, test_ders_kirilimi.csv, anlasma_seviyesi.csv,
                     yontemler_test.png, kalibrasyon.png, ozellik_onemi.png
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd

UYE_VARSAYILAN = {"base": "base", "sft": "q4_310", "dpo": "dpo50"}   # üye adı -> dosya öneki
PC = [f"p_{x}" for x in "ABCDE"]
YANSIMA = r"wait|hmm|actually|let me re|double-check|recheck|bekle|aslında|tekrar kontrol"

# Öznitelik grupları
IZ = ["n_tok", "H_ort", "H_std", "H_max", "H_q90", "H_ilk", "H_son", "H_son64", "H_egim", "donum_100",
      "yuksek_H", "cusum_max", "cusum_yer", "lp_ort", "lp_min", "lp_q10", "dusuk_lp", "yansima", "tamam"]
CEV = ["p_max", "p_marj", "p_H"]                 # zorlanan adımdaki A–E dağılımı
DERS = ["d_fen", "d_mat", "d_sos", "d_tr"]
OY = ["oy_uye", "oy_tum"]                        # aynı cevabı veren diğer izlerin oranı


# ---------------------------------------------------------------------------
# Öznitelik çıkarma
# ---------------------------------------------------------------------------
def mat10(a):
    """top10 dizisini (T, 10) float matrise çevirir; eksik değerler -1e9 (olasılık ~0)."""
    if np.asarray(a).dtype == object:
        rows = [sorted((x.values() if isinstance(x, dict) else x), reverse=True)[:10] for x in a]
        a = [list(r) + [-1e9] * (10 - len(r)) for r in rows]
    return np.nan_to_num(np.asarray(a, dtype=float), nan=-1e9, neginf=-1e9)


def iz_ozellik(v):
    """Bir izin token düzeyindeki logprob'larından yörünge öznitelikleri.

    H: token başına entropi. İlk 10 token'ın olasılıkları + geri kalan olasılık kütlesi tek bir
       "diğer" sınıfı gibi alınarak yaklaşık hesaplanır.
    donum_100: ortalama + 2σ'yı aşan entropi sıçramalarının 100 token'a düşen sayısı.
    cusum: entropinin ortalamadan kümülatif sapması (en büyük değeri ve konumu).
    lp_*: seçilen token'ların log-olasılık istatistikleri.
    """
    lp = mat10(v["top10"])
    sec = np.nan_to_num(np.asarray(v["secilen"], dtype=float), nan=-30, neginf=-30)
    if len(lp) < 2:
        return {}
    p = np.exp(lp)
    kalan = np.clip(1 - p.sum(1), 1e-12, 1)
    H = -(p * np.maximum(lp, -50)).sum(1) - kalan * np.log(kalan)
    T = len(H)
    q = max(T // 4, 1)
    t = np.arange(T)
    cs = np.cumsum(H - H.mean())
    esik = H.mean() + 2 * H.std()
    return dict(n_tok=T, H_ort=H.mean(), H_std=H.std(), H_max=H.max(), H_q90=np.quantile(H, .9),
                H_ilk=H[:q].mean(), H_son=H[-q:].mean(), H_son64=H[-64:].mean(),
                H_egim=np.polyfit(t, H, 1)[0] * T, donum_100=(H > esik).sum() * 100 / T,
                yuksek_H=(H > 1.5).mean(), cusum_max=np.abs(cs).max() / T,
                cusum_yer=np.abs(cs).argmax() / T, lp_ort=sec.mean(), lp_min=sec.min(),
                lp_q10=np.quantile(sec, .1), dusuk_lp=(sec < np.log(.5)).mean())


def yukle(out, onek, bolum, uye):
    """Bir üyenin bir bölümdeki (val/test) bütün izlerini CSV + PKL'den okur."""
    ad = f"{onek}_{bolum}_n4"
    fs = sorted(glob.glob(f"{out}/{ad}_p*.csv"))
    assert fs, f"dosya yok: {ad}"
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["soru"] = d["id"].astype(str).str.split("#").str[0]
    d["key"] = [i if "#" in str(i) else f"{i}#{z}" for i, z in zip(d["id"], d["iz"])]
    oz = {}
    for f in sorted(glob.glob(f"{out}/{ad}_p*_ozn.pkl")):
        for k, v in pickle.load(open(f, "rb")).items():
            oz[k] = iz_ozellik(v)
    d = d.join(pd.DataFrame.from_dict(oz, orient="index"), on="key")
    d["uye"] = uye
    print(f"{uye:5s} {bolum:4s}: {len(d)} iz, {d.soru.nunique()} soru, ozelligi eksik {d['n_tok'].isna().sum()}")
    return d


def hazirla(ana, out, uye, bolum):
    """Bütün üyelerin izlerini birleştirir; cevap, bağlam ve oy özniteliklerini ekler."""
    D = pd.concat([yukle(out, o, bolum, u) for u, o in uye.items()], ignore_index=True)
    D["anahtar"] = D.soru.map(dict(zip(ana.id, ana.cevap)))
    D["ders"] = D.soru.map(dict(zip(ana.id, ana.ders)))
    D["ok"] = (D.cevap == D.anahtar).astype(int)
    D["kesildi"] = D.kesildi.astype(bool).astype(int)
    D["tamam"] = 1 - D.kesildi                      # düşünmesini bitirdi mi (en güçlü tekil sinyal)
    P = D[PC].fillna(0).values
    Ps = np.sort(P, 1)
    D["p_max"] = Ps[:, -1]
    D["p_marj"] = Ps[:, -1] - Ps[:, -2]
    D["p_H"] = -(P * np.log(P + 1e-12)).sum(1)
    # Oy payları: aynı üyenin diğer 3 izi / bütün diğer 11 iz içinde aynı cevabı verenlerin oranı
    for grup, ad in [(["soru", "uye"], "oy_uye"), (["soru"], "oy_tum")]:
        ayni = D.groupby(grup + ["cevap"])["cevap"].transform("size")
        top = D.groupby(grup)["cevap"].transform("size")
        D[ad] = ((ayni - 1) / (top - 1).clip(lower=1)).fillna(0)
    D["yansima"] = D.metin.fillna("").str.lower().str.count(YANSIMA) * 1000 / D.n_tok.fillna(1).clip(lower=1)
    for s in ["fen", "mat", "sos", "tr"]:
        D[f"d_{s}"] = (D.ders == s).astype(int)
    for u in uye:
        D[f"m_{u}"] = (D.uye == u).astype(int)
    return D


# ---------------------------------------------------------------------------
# Model, oylama ve ölçütler
# ---------------------------------------------------------------------------
def model():
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss", random_state=0)


def oyla(D, w, uyeler=None):
    """Soru başına ağırlıklı oy. w: ağırlık sütunu ya da None (her iz bir oy).

    Döner: soru -> seçilen cevap. Eşitlikte A–E olasılıklarının toplamı (çok küçük katsayıyla) karar verir.
    """
    X = D if uyeler is None else D[D.uye.isin(uyeler)]
    X = X.dropna(subset=["cevap"])
    ag = X[w] if w else pd.Series(1.0, index=X.index)
    psum = X[PC].fillna(0).sum(axis=1) * 1e-6
    s = (ag + psum).groupby([X.soru, X.cevap]).sum().reset_index(name="puan")
    return s.loc[s.groupby("soru").puan.idxmax()].set_index("soru").cevap


def dogruluk(secim, D):
    """Seçilen cevapları anahtarla karşılaştırır: soru -> 1/0."""
    a = D.drop_duplicates("soru").set_index("soru").anahtar
    return (secim.reindex(a.index) == a).astype(int)


def ic_auroc(D, w):
    """Soru içi AUROC: aynı sorunun doğru ve yanlış izlerini ayırma gücü (yalnız karışık sorular)."""
    from sklearn.metrics import roc_auc_score
    a = [roc_auc_score(g.ok, g[w]) for _, g in D.groupby("soru") if g.ok.nunique() == 2]
    return float(np.mean(a)) if a else np.nan


def xgb_deney(V, T, oz, ad):
    """Val'de katman dışı (OOF) tahmin, testte val'in tamamıyla eğitilmiş model."""
    from sklearn.model_selection import GroupKFold
    V[ad] = 0.0
    for tr, te in GroupKFold(5).split(V, V.ok, V.soru):
        m = model().fit(V.iloc[tr][oz], V.ok.iloc[tr])
        V.loc[V.index[te], ad] = m.predict_proba(V.iloc[te][oz])[:, 1]
    m = model().fit(V[oz], V.ok)
    T[ad] = m.predict_proba(T[oz])[:, 1]
    return m


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def calistir(ana, out=None, uye=None, rapor=None, grafik=True):
    """Bütün ensemble deneylerini çalıştırır, tabloları yazdırır ve kaydeder.

    Döner: V (val izleri), T (test izleri), S (yöntem × bölüm sonuç tablosu).
    """
    from scipy.stats import binomtest
    from sklearn.metrics import brier_score_loss, roc_auc_score
    import tyt_ortak
    out = out or tyt_ortak.OUT
    uye = uye or UYE_VARSAYILAN
    rapor = rapor or f"{out}/rapor"
    os.makedirs(rapor, exist_ok=True)
    MOD = [f"m_{u}" for u in uye]

    V, T = hazirla(ana, out, uye, "val"), hazirla(ana, out, uye, "test")
    # Basit kural: düşünmesini bitiren iz 1, kesilen iz 0,5 oy
    for D in (V, T):
        D["agr_tamam"] = np.where(D.tamam == 1, 1.0, 0.5)

    deneyler = {"XGB-A (yorunge)": IZ + DERS + MOD,
                "XGB-B (+cevap olas.)": IZ + CEV + DERS + MOD,
                "XGB-C (+oy payi)": IZ + CEV + DERS + MOD + OY}
    modeller = {ad: xgb_deney(V, T, oz, ad) for ad, oz in deneyler.items()}

    satirlar, secimler = [], {}
    for bolum, D in [("val", V), ("test", T)]:
        def ekle(yontem, secim, w=None):
            dg = dogruluk(secim, D)
            secimler[(bolum, yontem)] = dg
            r = dict(bolum=bolum, yontem=yontem, dogruluk=dg.mean())
            if w:
                r.update(AUROC=roc_auc_score(D.ok, D[w]), icAUROC=ic_auroc(D, w),
                         Brier=brier_score_loss(D.ok, D[w].clip(0, 1)))
            satirlar.append(r)

        for u in uye:
            satirlar.append(dict(bolum=bolum, yontem=f"tek ornek: {u}", dogruluk=D[D.uye == u].ok.mean()))
            ekle(f"cogunluk: {u}", oyla(D, None, [u]))
        ekle("cogunluk: tum uyeler", oyla(D, None))
        ekle("tamamlanan x2 agirlik", oyla(D, "agr_tamam"))
        ekle("p_max agirlikli", oyla(D, "p_max"), "p_max")
        for ad in deneyler:
            ekle(ad, oyla(D, ad), ad)
        o = D.groupby("soru").ok.max()
        secimler[(bolum, "oracle")] = o
        satirlar.append(dict(bolum=bolum, yontem="oracle (izlerden biri dogru)", dogruluk=o.mean()))

    S = pd.DataFrame(satirlar)
    tablo = S.pivot_table(index="yontem", columns="bolum", values="dogruluk", sort=False).round(3)
    print("\n=== DOGRULUK ===\n", tablo.to_string())
    print("\n=== GUVEN OLCUTLERI ===\n", S.dropna(subset=["AUROC"]).round(3).to_string(index=False))
    S.to_csv(f"{rapor}/ensemble_sonuclar.csv", index=False)

    # Test ders kırılımı
    dersler = T.drop_duplicates("soru").set_index("soru").ders
    kir = pd.DataFrame({y: secimler[("test", y)].groupby(dersler).mean()
                        for (b, y) in secimler if b == "test"}).T.round(3)
    print("\n=== TEST: DERS KIRILIMI ===\n", kir.to_string())
    kir.to_csv(f"{rapor}/test_ders_kirilimi.csv")

    # Anlamlılık: val'de en iyi XGB vs val'de en iyi tek üye çoğunluğu (testte, eşleştirilmiş)
    val_d = lambda a: S[(S.bolum == "val") & (S.yontem == a)].dogruluk.iloc[0]
    en_iyi_xgb = max(deneyler, key=val_d)
    en_iyi_tek = max([f"cogunluk: {u}" for u in uye], key=val_d)
    a, b = secimler[("test", en_iyi_xgb)], secimler[("test", en_iyi_tek)]
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0       # kesin McNemar
    rng = np.random.default_rng(0)
    fark = (a - b).values
    bs = [fark[rng.integers(0, len(fark), len(fark))].mean() for _ in range(5000)]   # bootstrap
    print(f"\n=== ANLAMLILIK (test, val'de secilen) ===\n{en_iyi_xgb} vs {en_iyi_tek}: "
          f"fark {fark.mean():+.3f}, %95 GA [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}], "
          f"McNemar: {n10} kazanc / {n01} kayip, p={p:.3f}")

    # Çeşitlilik: üye çoğunluklarının soru bazında doğruluk korelasyonu
    C = pd.DataFrame({u: secimler[("test", f"cogunluk: {u}")] for u in uye})
    print("\n=== CESITLILIK (test, uye cogunluklari) ===")
    uyeler = list(uye)
    for i, u in enumerate(uyeler):
        for v in uyeler[i + 1:]:
            print(f"{u}-{v}: ikisi de yanlis {((C[u] == 0) & (C[v] == 0)).mean():.3f} | "
                  f"yalniz biri dogru {(C[u] != C[v]).mean():.3f} | korelasyon {C[u].corr(C[v]):.3f}")

    # Anlaşma seviyesi: en çok oy alan cevabın payına göre doğruluk
    mx = T.groupby(["soru", "cevap"]).size().groupby("soru").max() / T.groupby("soru").size()
    bins = pd.cut(mx, [0, .5, .75, .99, 1.0], labels=["<=%50", "%50-75", "%75-99", "oybirligi"])
    ag = pd.DataFrame({"pay": bins.value_counts(normalize=True).sort_index(),
                       "cogunluk": secimler[("test", "cogunluk: tum uyeler")].groupby(bins, observed=False).mean(),
                       en_iyi_xgb: secimler[("test", en_iyi_xgb)].groupby(bins, observed=False).mean()}).round(3)
    print("\n=== ANLASMA SEVIYESINE GORE (test) ===\n", ag.to_string())
    ag.to_csv(f"{rapor}/anlasma_seviyesi.csv")

    if grafik:
        _grafikler(T, tablo, modeller, deneyler, en_iyi_xgb, rapor)
    print(f"\nTablolar ve grafikler: {rapor}")
    return V, T, S


def _grafikler(T, tablo, modeller, deneyler, en_iyi_xgb, rapor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) Yöntemlerin test doğruluğu
    tt = tablo["test"].drop(index=[i for i in tablo.index if i.startswith("tek ornek")]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(tt.index, tt.values, color="#4C72B0")
    for i, v in enumerate(tt.values):
        ax.text(v + .003, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(tt.min() - .05, min(1, tt.max() + .05))
    ax.set_xlabel("Test dogrulugu (2025-2026)")
    ax.set_title("Ensemble yontemleri - test")
    fig.tight_layout(); fig.savefig(f"{rapor}/yontemler_test.png", dpi=150); plt.close(fig)

    # 2) Kalibrasyon: tahmin edilen güven vs gerçek doğruluk (10 eşit kümede)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for w, et in [("p_max", "ham p_max"), (en_iyi_xgb, en_iyi_xgb)]:
        q = pd.qcut(T[w].rank(method="first"), 10, labels=False)
        g = T.groupby(q).agg(tah=(w, "mean"), ger=("ok", "mean"))
        ax.plot(g.tah, g.ger, "o-", label=et)
    ax.set_xlabel("Tahmin edilen guven"); ax.set_ylabel("Gercek dogruluk"); ax.legend(fontsize=8)
    ax.set_title("Kalibrasyon (test, iz bazinda)")
    fig.tight_layout(); fig.savefig(f"{rapor}/kalibrasyon.png", dpi=150); plt.close(fig)

    # 3) Özellik önemi
    imp = pd.Series(modeller[en_iyi_xgb].feature_importances_, deneyler[en_iyi_xgb]).sort_values()[-15:]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(imp.index, imp.values, color="#55A868")
    ax.set_title(f"Ozellik onemi: {en_iyi_xgb}")
    fig.tight_layout(); fig.savefig(f"{rapor}/ozellik_onemi.png", dpi=150); plt.close(fig)


def uye_ablasyonu(ana, out=None):
    """Her üyeyi sırayla çıkarıp ensemble'ı yeniden kurar (grafiksiz).

    Not: Bir üye çıkınca iz sayısı 12'den 8'e iner; kaybın bir kısmı oy sayısından gelir.
    Adil karşılaştırma: aynı sayıda iz götüren üyeleri (ör. base yok vs SFT yok) birbiriyle kıyaslamak.
    """
    import tyt_ortak
    out = out or tyt_ortak.OUT
    setler = {"hepsi": UYE_VARSAYILAN,
              "base yok": {"sft": "q4_310", "dpo": "dpo50"},
              "sft yok": {"base": "base", "dpo": "dpo50"},
              "dpo yok": {"base": "base", "sft": "q4_310"}}
    satirlar = ["cogunluk: tum uyeler", "XGB-B (+cevap olas.)", "oracle (izlerden biri dogru)"]
    sonuc = {}
    for ad, u in setler.items():
        print(f"\n########## {ad} ##########")
        _, _, S = calistir(ana, out, u, rapor=f"{out}/rapor_{ad.replace(' ', '_')}", grafik=False)
        sonuc[ad] = S.pivot_table(index="yontem", columns="bolum", values="dogruluk", sort=False).loc[satirlar].stack()
    ozet = pd.DataFrame(sonuc).round(3)
    print("\n=== UYE ABLASYONU ===\n", ozet.to_string())
    os.makedirs(f"{out}/rapor", exist_ok=True)
    ozet.to_csv(f"{out}/rapor/uye_ablasyonu.csv")
    return ozet
