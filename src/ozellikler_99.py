"""
Önceki çalışmanın (gsm8k_tr, XGBoost doğruluk tahmini) 99 yörünge özniteliği ve ablasyon.

Kullanım (04_ensemble.ipynb):
    import ozellikler_99 as F
    V99, T99, S99 = F.calistir(ana)

Seriler (her üretilen token için, yalnızca düşünme bölümünde, yani </think> öncesi):
    t10 : ilk 10 token'ın olasılık toplamı
    t1  : en olası token'ın olasılığı
    t12 : en olası iki token'ın olasılık farkı
    ent : token entropisi (ilk 10 + kalan kütle ile yaklaşık)
  Her seri hareketli ortalamayla düzleştirilir. Pencere = max(MA_MIN, MA_ORAN × uzunluk):
  izler 300–2048 token olduğundan pencere uzunlukla ölçeklenir (önceki veri ~220–250 token'dı).

Öznitelikler, önceki çalışmadaki `feature_cıkar` ile birebir aynı tanımlara sahiptir:
  her seri için 22 öznitelik (istatistik, bölüm ortalamaları, trend, MADD, A*-benzeri düşüş,
  1. ve 2. türev, dönüm noktaları) + 11 genel öznitelik = 99.

Ablasyon (val katman dışı / test):
  E0 yalnız bağlam (tamamlandı mı, cevap olasılıkları, ders, üye)
  E1 önceki 10            E2 tüm 99
  E3 önceki 10 + bağlam   E4 tüm 99 + bağlam
  E5 bu veride seçilen 10 + bağlam (seçim her katmanın içinde yapılır → seçim yanlılığı yok)

Önceki çalışmadan bir düzeltme: orada early stopping için test seti eval_set olarak verilmişti
(test bilgisinin modele sızması). Burada test hiçbir aşamada kullanılmıyor.
"""
import glob
import os
import pickle
import time

import numpy as np
import pandas as pd

UYE_VARSAYILAN = {"base": "base", "sft": "q4_310", "dpo": "dpo50"}
PC = [f"p_{x}" for x in "ABCDE"]
MA_ORAN, MA_MIN = 0.02, 5

# Önceki çalışmada ablasyonla seçilen 10 öznitelik
SECILEN10 = ["num_tokens", "t12_son_donum_pos", "t1_son_donum_pos", "ent_final", "t10_son_donum_pos",
             "ent_cumulative_drop", "ent_son_mean", "ent_dusuk_oran", "t12_cumulative_drop", "t1_cumulative_drop"]


def think_id():
    """</think> token'ının kimliği (Qwen3.5'te 248069). Bulunamazsa izin tamamı kullanılır."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B").convert_tokens_to_ids("</think>")
    except Exception:
        return None


def mat10(a):
    if np.asarray(a).dtype == object:
        rows = [sorted((x.values() if isinstance(x, dict) else x), reverse=True)[:10] for x in a]
        a = [list(r) + [-1e9] * (10 - len(r)) for r in rows]
    return np.nan_to_num(np.asarray(a, dtype=float), nan=-1e9, neginf=-1e9)


def seriler(v, tid, ma_oran=MA_ORAN, ma_min=MA_MIN):
    """Düşünme bölümü için dört seriyi hesaplar ve hareketli ortalamayla düzleştirir."""
    lp = mat10(v["top10"])
    ids = np.asarray(v["token_ids"])
    if tid is not None and len(ids) == len(lp):
        k = np.where(ids == tid)[0]
        if len(k) and k[0] > 10:
            lp = lp[:k[0]]
    p = np.exp(lp)
    kalan = np.clip(1 - p.sum(1), 1e-12, 1)
    ent = -(p * np.maximum(lp, -50)).sum(1) - kalan * np.log(kalan)
    S = {"t10": p.sum(1), "t1": p[:, 0], "t12": p[:, 0] - p[:, 1], "ent": ent}
    n = len(ent)
    w = max(ma_min, int(round(ma_oran * n)))
    if n < w + 8:                         # çok kısa izlerde pencere küçültülür
        w = max(1, n // 4)
    return {k: np.convolve(s, np.ones(w) / w, mode="valid") for k, s in S.items()}


def feature_cikar(ma, num_tokens):
    """Önceki çalışmadaki feature_cıkar ile aynı tanımlar (99 öznitelik)."""
    from scipy.stats import spearmanr
    t10, t1, t12, ent = ma["t10"], ma["t1"], ma["t12"], ma["ent"]
    n = len(t10)
    if n < 6:
        return {}
    ilk = max(1, int(n * 0.33))
    son = max(1, int(n * 0.67))
    f = {}
    for isim, seri in [("t10", t10), ("t1", t1), ("t12", t12), ("ent", ent)]:
        # 1) istatistiksel özetler
        f[f"{isim}_mean"] = float(np.mean(seri)); f[f"{isim}_std"] = float(np.std(seri))
        f[f"{isim}_min"] = float(np.min(seri)); f[f"{isim}_max"] = float(np.max(seri))
        # 2) bölümsel ortalamalar (ilk ve son üçte bir) ve 3) trend
        f[f"{isim}_ilk_mean"] = float(np.mean(seri[:ilk])); f[f"{isim}_son_mean"] = float(np.mean(seri[son:]))
        f[f"{isim}_trend"] = f[f"{isim}_son_mean"] - f[f"{isim}_ilk_mean"]
        # 4) dalgalanma: komşu değerler arası ortalama mutlak fark
        f[f"{isim}_madd"] = float(np.mean(np.abs(np.diff(seri))))
        # 5) A*-benzeri sapma: güven ölçülerinde düşüş, entropide artış "sapma" sayılır
        sap = np.maximum(0, -np.diff(seri)) if isim != "ent" else np.maximum(0, np.diff(seri))
        f[f"{isim}_max_drop"] = float(np.max(sap)); f[f"{isim}_drop_pos"] = float(np.argmax(sap) / n)
        f[f"{isim}_cumulative_drop"] = float(np.sum(sap))
        # 9) türevler: hız (d1) ve ivme (d2)
        d1 = np.diff(seri); d2 = np.diff(d1)
        f[f"{isim}_d1_mean"] = float(np.mean(d1)); f[f"{isim}_d1_std"] = float(np.std(d1))
        f[f"{isim}_d1_max"] = float(np.max(d1)); f[f"{isim}_d1_min"] = float(np.min(d1))
        f[f"{isim}_d2_mean"] = float(np.mean(d2)); f[f"{isim}_d2_std"] = float(np.std(d2))
        f[f"{isim}_d2_max"] = float(np.max(d2)); f[f"{isim}_d2_min"] = float(np.min(d2))
        # dönüm noktaları: ikinci türevin işaret değiştirdiği yerler
        donum = np.where(np.diff(np.sign(d2)) != 0)[0]
        f[f"{isim}_donum_sayisi"] = float(len(donum) / n)
        f[f"{isim}_ilk_donum_pos"] = float(donum[0] / n if len(donum) else 0.5)
        f[f"{isim}_son_donum_pos"] = float(donum[-1] / n if len(donum) else 0.5)
    # 6) eşik oranları
    f["ent_yuksek_oran"] = float(np.sum(ent > 1.0) / n); f["ent_dusuk_oran"] = float(np.sum(ent < 0.2) / n)
    f["t10_dusuk_oran"] = float(np.sum(t10 < 0.985) / n); f["t12_dusuk_oran"] = float(np.sum(t12 < 0.5) / n)
    # 7) konumsal
    f["ent_max_pos"] = float(np.argmax(ent) / n); f["t12_min_pos"] = float(np.argmin(t12) / n)
    # 8) "Entropy trajectory shape" makalesinin öznitelikleri
    ed = np.diff(ent)
    f["ent_violation_count"] = float(np.sum(ed < 0) / n)
    f["ent_max_positive_delta"] = float(np.max(np.maximum(0, ed)))
    f["ent_monotonicity"] = float(spearmanr(np.arange(n), ent)[0]) if np.std(ent) > 0 else 0.0
    f["ent_final"] = float(ent[-1])
    # 10) uzunluk (izin tamamı, cevap bölümü dahil)
    f["num_tokens"] = float(num_tokens)
    return f


def yukle(out, onek, bolum, uye, tid):
    ad = f"{onek}_{bolum}_n4"
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{out}/{ad}_p*.csv"))], ignore_index=True)
    d["soru"] = d["id"].astype(str).str.split("#").str[0]
    d["key"] = [i if "#" in str(i) else f"{i}#{z}" for i, z in zip(d["id"], d["iz"])]
    ntok = dict(zip(d.key, d.n_token))
    oz = {}
    for f in sorted(glob.glob(f"{out}/{ad}_p*_ozn.pkl")):
        for k, v in pickle.load(open(f, "rb")).items():
            oz[k] = feature_cikar(seriler(v, tid), ntok.get(k, len(v["token_ids"])))
    d = d.join(pd.DataFrame.from_dict(oz, orient="index"), on="key")
    d["uye"] = uye
    return d


def hazirla(ana, out, uye, bolum, tid):
    t0 = time.time()
    D = pd.concat([yukle(out, o, bolum, u, tid) for u, o in uye.items()], ignore_index=True)
    D["anahtar"] = D.soru.map(dict(zip(ana.id, ana.cevap)))
    D["ders"] = D.soru.map(dict(zip(ana.id, ana.ders)))
    D["ok"] = (D.cevap == D.anahtar).astype(int)
    D["tamam"] = 1 - D.kesildi.astype(bool).astype(int)
    P = D[PC].fillna(0).values
    Ps = np.sort(P, 1)
    D["p_max"] = Ps[:, -1]; D["p_marj"] = Ps[:, -1] - Ps[:, -2]; D["p_H"] = -(P * np.log(P + 1e-12)).sum(1)
    for s in ["fen", "mat", "sos", "tr"]:
        D[f"d_{s}"] = (D.ders == s).astype(int)
    for u in uye:
        D[f"m_{u}"] = (D.uye == u).astype(int)
    print(f"{bolum}: {len(D)} iz, oznitelik eksik {D['t10_mean'].isna().sum()} | {time.time() - t0:.0f} sn")
    return D


def model():
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss", random_state=0)


def oyla(D, w):
    X = D.dropna(subset=["cevap"])
    s = (X[w] + X[PC].fillna(0).sum(axis=1) * 1e-6).groupby([X.soru, X.cevap]).sum().reset_index(name="puan")
    sec = s.loc[s.groupby("soru").puan.idxmax()].set_index("soru").cevap
    a = D.drop_duplicates("soru").set_index("soru").anahtar
    return (sec.reindex(a.index) == a).astype(int)


def ic_auroc(D, col):
    from sklearn.metrics import roc_auc_score
    a = [roc_auc_score(g.ok, g[col]) for _, g in D.groupby("soru") if g.ok.nunique() == 2 and g[col].notna().all()]
    return float(np.mean(a)) if a else np.nan


def deney(V, T, oz, ad):
    from sklearn.model_selection import GroupKFold
    V[ad] = 0.0
    for tr, te in GroupKFold(5).split(V, V.ok, V.soru):
        m = model().fit(V.iloc[tr][oz], V.ok.iloc[tr])
        V.loc[V.index[te], ad] = m.predict_proba(V.iloc[te][oz])[:, 1]
    m = model().fit(V[oz], V.ok)
    T[ad] = m.predict_proba(T[oz])[:, 1]
    return m


def secimli(V, T, havuz, baglam, ad, k=10):
    """Her katmanda: önce tüm havuzla eğit, en önemli k özniteliği seç, seçilenlerle yeniden eğit."""
    from sklearn.model_selection import GroupKFold
    V[ad] = 0.0
    for tr, te in GroupKFold(5).split(V, V.ok, V.soru):
        m = model().fit(V.iloc[tr][havuz + baglam], V.ok.iloc[tr])
        sec = pd.Series(m.feature_importances_, havuz + baglam)[havuz].nlargest(k).index.tolist()
        m2 = model().fit(V.iloc[tr][sec + baglam], V.ok.iloc[tr])
        V.loc[V.index[te], ad] = m2.predict_proba(V.iloc[te][sec + baglam])[:, 1]
    m = model().fit(V[havuz + baglam], V.ok)
    sec = pd.Series(m.feature_importances_, havuz + baglam)[havuz].nlargest(k).index.tolist()
    m2 = model().fit(V[sec + baglam], V.ok)
    T[ad] = m2.predict_proba(T[sec + baglam])[:, 1]
    return m2, sec


def calistir(ana, out=None, uye=None, rapor=None):
    from sklearn.metrics import brier_score_loss, roc_auc_score
    import tyt_ortak
    out = out or tyt_ortak.OUT
    uye = uye or UYE_VARSAYILAN
    rapor = rapor or f"{out}/rapor"
    os.makedirs(rapor, exist_ok=True)
    tid = think_id()
    print("</think> token id:", tid, f"| MA penceresi: max({MA_MIN}, %{MA_ORAN * 100:.0f} x uzunluk)")

    V, T = hazirla(ana, out, uye, "val", tid), hazirla(ana, out, uye, "test", tid)
    F99 = [c for c in V.columns if c.startswith(("t10_", "t1_", "t12_", "ent_"))] + ["num_tokens"]
    BAGLAM = ["tamam", "p_max", "p_marj", "p_H", "d_fen", "d_mat", "d_sos", "d_tr"] + [f"m_{u}" for u in uye]
    print("oznitelik sayisi:", len(F99))

    # 1) Tek tek ayırt edicilik (val, soru içi AUROC; yönden bağımsız: |AUROC - 0,5| + 0,5)
    tek = pd.Series({c: ic_auroc(V, c) for c in F99})
    tek = (tek - 0.5).abs().add(0.5).sort_values(ascending=False)
    sira = {c: i + 1 for i, c in enumerate(tek.index)}
    print("\n=== TEK BASINA EN AYIRT EDICI 15 OZNITELIK (val, soru ici AUROC) ===")
    print(tek.head(15).round(3).to_string())
    print("\nOnceki calismanin 10'unun bu verideki sirasi (99 icinde):", {c: sira.get(c) for c in SECILEN10})
    tek.to_csv(f"{rapor}/oznitelik_tek_auroc.csv")

    # 2) Ablasyon
    E = {"E1 onceki 10": SECILEN10, "E2 tum 99": F99,
         "E3 onceki 10 + baglam": SECILEN10 + BAGLAM, "E4 tum 99 + baglam": F99 + BAGLAM,
         "E0 yalniz baglam": BAGLAM}
    modeller = {ad: deney(V, T, oz, ad) for ad, oz in E.items()}
    _, sec5 = secimli(V, T, F99, BAGLAM, "E5 bu veride secilen 10 + baglam")
    print("\nE5'in tum val ile sectigi 10 oznitelik:", sec5)

    satir = []
    for ad in list(E) + ["E5 bu veride secilen 10 + baglam"]:
        for bolum, D in [("val", V), ("test", T)]:
            satir.append(dict(deney=ad, bolum=bolum, oy_dogruluk=oyla(D, ad).mean(),
                              AUROC=roc_auc_score(D.ok, D[ad]), icAUROC=ic_auroc(D, ad),
                              Brier=brier_score_loss(D.ok, D[ad])))
    S = pd.DataFrame(satir)
    print("\n=== ABLASYON (val = katman disi, test = val ile egitilmis model) ===")
    print(S.pivot_table(index="deney", columns="bolum", values=["oy_dogruluk", "icAUROC", "Brier"],
                        sort=False).round(3).to_string())
    S.to_csv(f"{rapor}/ablasyon_99.csv", index=False)

    imp = pd.Series(modeller["E4 tum 99 + baglam"].feature_importances_, F99 + BAGLAM).sort_values(ascending=False)
    print("\n=== E4 (99 + baglam) EN ONEMLI 15 ===\n", imp.head(15).round(3).to_string())
    imp.to_csv(f"{rapor}/oznitelik_onemi_99.csv")
    cols = ["key", "uye", "soru", "ok"] + F99 + BAGLAM
    V[cols].to_csv(f"{rapor}/oznitelikler_val.csv", index=False)
    T[cols].to_csv(f"{rapor}/oznitelikler_test.csv", index=False)
    print(f"\nTablolar: {rapor}")
    return V, T, S
