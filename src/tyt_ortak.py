"""
TYT Ensembles (Kolektif Öğrenme 2026/1, Ödev 3) — ortak ayarlar ve yardımcı fonksiyonlar.

Bütün notebook'lar bu modülü kullanır. Colab'da:

    import sys; sys.path.append("/content/drive/MyDrive/Colab Notebooks")
    import tyt_ortak as T

İçerik
  1. Yollar ve sabitler
  2. Veri: cevap anahtarı, görsel yolları, eğitim / doğrulama / test bölümleri
  3. İstem (prompt) ve cevap ayıklama
  4. vLLM ile değerlendirme (Degerlendirici sınıfı): örnekleme, bütçe zorlaması, logprob kaydı
  5. LoRA: model yükleme, LoRA uygulama, SFT eğitim örneği kodlama
  6. LoRA adaptörünü base modele gömme (merge)
  7. Kayıtlı sonuçları okuma

Ağır kütüphaneler (torch, vllm, transformers, peft) fonksiyonların içinde import edilir;
böylece modül, GPU'suz bir analiz notebook'unda da sorunsuz yüklenir.
"""
import glob
import os
import pickle
import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Yollar ve sabitler
# ---------------------------------------------------------------------------
KOK = "/content/drive/MyDrive/Colab Notebooks"
OUT = f"{KOK}/ciktilar"            # değerlendirme çıktıları, LoRA checkpoint'leri, rapor tabloları
SFT_VERI = f"{KOK}/sft_veri"       # SFT eğitim verileri (jsonl)
GORSEL = f"{KOK}/tyt soruları"     # soru görselleri + tyt_cevap_anahtari.xlsx
MODEL_ID = "Qwen/Qwen3.5-4B"       # öğrenci model (bütün deneylerin başlangıç noktası)

# Bütün eğitim ve değerlendirmelerde aynı istem kullanıldı.
SORU = "Soruyu çöz. Son satıra yalnızca 'Cevap: X' yaz (X ∈ A–E)."
HARF = "ABCDE"

# Qwen3.5'in düşünme modu için önerdiği örnekleme ayarları.
# Base, SFT ve DPO modellerinin raporlanan bütün sonuçları bu ayarlarla alındı.
SP_VARSAYILAN = dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)

# LoRA'nın eklendiği doğrusal katmanlar: dil modelindeki dikkat (q/k/v/o), Gated DeltaNet
# projeksiyonları (in_proj_qkv, in_proj_z, out_proj) ve MLP (gate/up/down).
# Görsel kodlayıcı (visual), lm_head ve DeltaNet'in küçük kapı parametreleri (in_proj_a/b) dışarıda.
LORA_HEDEF = (r"^(?!.*visual).*\.(?:q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj"
              r"|gate_proj|up_proj|down_proj)$")


# ---------------------------------------------------------------------------
# 2. Veri
# ---------------------------------------------------------------------------
def anahtar_yukle(gorsel_kok=GORSEL):
    """Cevap anahtarını okur ve her soruya görsel dosyasının tam yolunu ekler (`yol` sütunu).

    Excel'in `sorular` sayfasındaki sütunlar: id, yil, kaynak, ders, alt_ders, no, gorsel, cevap,
    sekilli, ortak_grup, alternatif, kume, not. `kume`: egitim / dogrulama / test.
    Görseller alt klasörlerde olduğu için dosya adı -> tam yol eşlemesi bir kez çıkarılır.
    """
    ana = pd.read_excel(f"{gorsel_kok}/tyt_cevap_anahtari.xlsx", sheet_name="sorular")
    idx = {os.path.basename(p): p for p in glob.glob(f"{gorsel_kok}/**/*.png", recursive=True)}
    ana["yol"] = ana.gorsel.map(lambda g: g if os.path.exists(str(g)) else idx.get(os.path.basename(str(g))))
    return ana


def bolumler(ana):
    """Eğitim (2017–2022 + MEBİ, 1624 soru), doğrulama (2023–2024, 250) ve test (2025–2026, 250).

    Eğitimden cevabı boş olan sorular çıkarılır (2019_mat_07 iptal edildi).
    """
    egitim = ana[(ana.kume == "egitim") & ana.cevap.notna()].reset_index(drop=True)
    val = ana[ana.kume == "dogrulama"].reset_index(drop=True)
    test = ana[ana.kume == "test"].reset_index(drop=True)
    return egitim, val, test


# ---------------------------------------------------------------------------
# 3. İstem ve cevap ayıklama
# ---------------------------------------------------------------------------
def istem_olustur(proc):
    """Sohbet şablonuyla istem metnini üretir: [görsel] + SORU, düşünme modu açık.

    Metin `<|im_start|>assistant\\n<think>\\n` ile biter; model düşünmeye buradan başlar.
    Görsel yer tutucusu şablon içinde kalır, gerçek görsel vLLM'e / işlemciye ayrıca verilir.
    """
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": SORU}]}]
    istem = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert istem.endswith("<think>\n"), istem[-60:]
    return istem


def cevap_bul(metin):
    """Metindeki son 'Cevap: X' ifadesinden harfi çıkarır (yoksa None)."""
    m = re.findall(r"Cevap\s*[:：]\s*\**\(?([A-E])\b", metin)
    return m[-1] if m else None


# ---------------------------------------------------------------------------
# 4. vLLM ile değerlendirme
# ---------------------------------------------------------------------------
class Degerlendirici:
    """Bir modeli vLLM ile yükler; soruları örnekler, cevabı okur, yörüngeyi kaydeder.

    Her çözüm (iz) için iki aşama vardır:
      a) Örnekleme: model en fazla `butce` token düşünür/yazar (T=1.0 vb. SP_VARSAYILAN).
      b) Bütçe zorlaması: üretilen düşünme metninin sonuna `</think>\\n\\nCevap:` eklenir ve
         modelin bir sonraki token için A–E olasılıkları okunur (p_A..p_E).
         Düşünme 2048 token'da kesilse bile böylece her izden bir cevap ve bir güven dağılımı alınır.
    Nihai cevap: düşünme bittiyse metindeki 'Cevap: X', bitmediyse zorlanan adımda en olası harf.

    Kaydedilenler (soru × deneme başına bir satır, CSV):
      id, iz (deneme no), dogru (anahtar), ders, metin_cevap, kesildi, n_token, metin, p_A..p_E, cevap
    lp > 0 ise ayrıca her üretilen token için (PKL):
      top10 (ilk 10 token'ın logprob'ları, büyükten küçüğe), secilen (seçilen token'ın logprob'u), token_ids
    Bu PKL dosyaları ensemble'daki yörünge özniteliklerinin kaynağıdır.
    """

    def __init__(self, model_yolu, max_num_seqs=32, gpu_mem=0.90, sp=None):
        from transformers import AutoProcessor
        from vllm import LLM
        self.model_yolu = model_yolu
        self.proc = AutoProcessor.from_pretrained(model_yolu)
        self.llm = LLM(model=model_yolu, max_model_len=8192, gpu_memory_utilization=gpu_mem,
                       limit_mm_per_prompt={"image": 1}, max_num_seqs=max_num_seqs)
        self.istem = istem_olustur(self.proc)
        self.sp = dict(sp or SP_VARSAYILAN)

    def coz_toplu(self, rows, butce=2048, n=1, lp=10):
        """`rows` (DataFrame: id, ders, cevap, yol) içindeki soruları n kez çözer."""
        from PIL import Image
        from vllm import SamplingParams
        imgs = [Image.open(y).convert("RGB") for y in rows.yol]
        sp = SamplingParams(n=n, max_tokens=butce, logprobs=lp or None, **self.sp)
        outs = self.llm.generate([{"prompt": self.istem, "multi_modal_data": {"image": im}} for im in imgs], sp)

        kayit, oz, zorla = [], {}, []
        for r, im, o in zip(rows.itertuples(), imgs, outs):
            for k, c in enumerate(o.outputs):
                t = c.text
                # (a) token düzeyinde yörünge: ilk 10 logprob + seçilen token'ın logprob'u
                if lp:
                    L = c.logprobs or []
                    top = np.full((len(L), 10), -1e9, np.float32)
                    sec = np.zeros(len(L), np.float32)
                    for j, (tid, d) in enumerate(zip(c.token_ids, L)):
                        v = sorted((x.logprob for x in d.values()), reverse=True)[:10]
                        top[j, :len(v)] = v
                        sec[j] = d[tid].logprob if tid in d else -30
                    oz[f"{r.id}#{k}"] = dict(top10=top, secilen=sec, token_ids=np.array(c.token_ids, np.int32))
                # (b) bütçe zorlaması için istem: düşünme metni + </think> Cevap:
                zorla.append({"prompt": self.istem + t.split("</think>")[0] + "\n</think>\n\nCevap:",
                              "multi_modal_data": {"image": im}})
                mc = cevap_bul(t.split("</think>")[-1]) if "</think>" in t else None
                kayit.append(dict(id=r.id, iz=k, dogru=r.cevap, ders=r.ders, metin_cevap=mc,
                                  kesildi=c.finish_reason == "length", n_token=len(c.token_ids), metin=t))

        # Zorlanan adım: tek token, açgözlü; A–E harflerinin olasılıkları normalize edilir.
        fo = self.llm.generate(zorla, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
        for kr, o in zip(kayit, fo):
            p = {h: 0.0 for h in HARF}
            for x in o.outputs[0].logprobs[0].values():
                h = (x.decoded_token or "").strip()
                if h in p:
                    p[h] += float(np.exp(x.logprob))
            s = sum(p.values()) or 1.0
            for h in HARF:
                kr[f"p_{h}"] = p[h] / s
            kr["cevap"] = kr["metin_cevap"] or max(p, key=p.get)
        return pd.DataFrame(kayit), oz

    def parcali_coz(self, rows, ad, butce=2048, parca=25, n=1, lp=10, out=None):
        """Soruları parçalar halinde çözer ve her parçayı Drive'a kaydeder.

        Dosyalar: {out}/{ad}_pNN.csv (+ lp>0 ise {ad}_pNN_ozn.pkl).
        Kayıtlı parçalar atlanır; oturum koparsa aynı çağrı kaldığı yerden devam eder.
        Uyarı: vLLM üretimi çalışırken hücreyi durdurmak motoru çökertir; oturumu yeniden başlatmak gerekir.
        """
        out = out or OUT
        parcalar = []
        for i in range(0, len(rows), parca):
            f = f"{out}/{ad}_p{i // parca:02d}.csv"
            if not os.path.exists(f):
                df, oz = self.coz_toplu(rows.iloc[i:i + parca], butce=butce, n=n, lp=lp)
                df.to_csv(f, index=False)
                if oz:
                    pickle.dump(oz, open(f.replace(".csv", "_ozn.pkl"), "wb"))
                print(f"{ad}: {min(i + parca, len(rows))}/{len(rows)} kaydedildi")
            parcalar.append(pd.read_csv(f))
        s = pd.concat(parcalar, ignore_index=True)
        s["ok"] = s.cevap == s.dogru
        print(f"{ad} | dogruluk={s.ok.mean():.3f} | kesilme={s.kesildi.mean():.2f} | ort_token={s.n_token.mean():.0f}")
        print(s.groupby("ders").ok.mean().round(3).to_dict())
        return s


# ---------------------------------------------------------------------------
# 5. LoRA ve SFT
# ---------------------------------------------------------------------------
def model_yukle(yol=MODEL_ID):
    """İşlemci + modeli bf16 olarak GPU'ya yükler (eğitim için; T4'te bf16 yok, L4/A100 gerekir)."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    proc = AutoProcessor.from_pretrained(yol)
    model = AutoModelForMultimodalLM.from_pretrained(yol, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    return proc, model


def lora_uygula(model, r=16, alpha=32, dropout=0.05):
    """LoRA katmanlarını ekler ve bellek için gradient checkpointing'i açar.

    enable_input_require_grads: embedding katmanı donmuş olduğundan girdilerin gradyanı yoktur;
    bu çağrı olmadan checkpoint'li bloklarda geri yayılım LoRA katmanlarına ulaşmaz.
    r=16 ile eğitilebilir parametre ~30,5M (%0,67).
    """
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=LORA_HEDEF, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    return model


def sft_ornegi(proc, istem, r):
    """Bir SFT örneğini kodlar: girdi = istem + görsel, hedef = düşünme metni + cevap.

    Hedef metin: "{cozum}\\n</think>\\n\\nCevap: {X}<|im_end|>"
    İstem token'larının etiketi -100 yapılır; kayıp yalnızca hedef üzerinde hesaplanır.
    `r`: dict (yol, cozum, cevap).
    """
    from PIL import Image
    img = Image.open(r["yol"]).convert("RGB")
    hedef = f"{r['cozum']}\n</think>\n\nCevap: {r['cevap']}<|im_end|>"
    plen = proc(text=[istem], images=[img], return_tensors="pt")["input_ids"].shape[1]
    enc = proc(text=[istem + hedef], images=[img], return_tensors="pt")
    lab = enc["input_ids"].clone()
    lab[:, :plen] = -100
    enc["labels"] = lab
    return enc


# ---------------------------------------------------------------------------
# 6. LoRA adaptörünü gömme
# ---------------------------------------------------------------------------
def lora_birlestir(taban, adaptor, cikis):
    """W' = W + (alpha/r)·B·A hesaplayıp tam bir model olarak kaydeder (vLLM bunu doğrudan yükler).

    taban: base modelin yolu/adı (DPO için Qwen4-SFT'nin birleştirilmiş hali).
    Not: /content altına kaydedilen model "oturumu yeniden başlat" ile silinmez,
    ama "çalışma zamanını sil" ile silinir.
    """
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    proc = AutoProcessor.from_pretrained(taban)
    b = AutoModelForMultimodalLM.from_pretrained(taban, dtype=torch.bfloat16, device_map="cuda")
    m = PeftModel.from_pretrained(b, adaptor).merge_and_unload()
    m.save_pretrained(cikis)
    proc.save_pretrained(cikis)
    del b, m
    gc.collect()
    torch.cuda.empty_cache()
    print("kaydedildi:", cikis)


# ---------------------------------------------------------------------------
# 7. Kayıtlı sonuçları okuma
# ---------------------------------------------------------------------------
def sonuc_oku(ad, out=None, ana=None):
    """{ad}_pNN.csv parçalarını birleştirir; `soru` ve (ana verilirse) `ok` sütunlarını ekler."""
    out = out or OUT
    fs = sorted(glob.glob(f"{out}/{ad}_p*.csv"))
    assert fs, f"bulunamadı: {ad}"
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["soru"] = d["id"].astype(str).str.split("#").str[0]
    if ana is not None:
        d["ok"] = d.cevap == d.soru.map(dict(zip(ana.id, ana.cevap)))
    else:
        d["ok"] = d.cevap == d.dogru
    return d


def cogunluk(d):
    """Soru başına çoğunluk oyu doğruluğu (eşitlikte p_A..p_E toplamı karar verir)."""
    pc = [f"p_{h}" for h in HARF]
    r = []
    for s, g in d.groupby("soru"):
        psum = g[pc].fillna(0).sum()
        say = g.cevap.dropna().value_counts()
        en = say[say == say.max()].index
        sec = max(en, key=lambda x: psum.get(f"p_{x}", 0)) if len(en) else None
        r.append(dict(soru=s, ders=g.ders.iloc[0], dogru=sec == g.dogru.iloc[0]))
    return pd.DataFrame(r)
