"""
Öğretmen çıktılarından SFT eğitim dosyalarını üretir (yerel bilgisayarda, CPU).

    python ogretmen_verisi_hazirla.py --klasor "<öğretmen çıktılarının klasörü>" \
        --excel "<tyt soruları>/tyt_cevap_anahtari.xlsx"

Üretilen dosyalar Drive'da `Colab Notebooks/sft_veri/` klasörüne yüklenir:

  Dosya             Kaynak                                              Deney
  sft_egitim.jsonl  agy_cozumler.jsonl (Gemini, kısa açıklama)          SFT1
  sft_uzun.jsonl    uzun_{fen,mat,sos,tr}.jsonl (Gemini, uzun "iç ses")  SFT2
  sft_q4_son.jsonl  qwen4_cozumler.jsonl + qwen4_high_ikinci_tur.jsonl   Qwen4-SFT

Ortak kurallar
  - Yalnızca öğretmenin DOĞRU çözdüğü sorular alınır (ok == True).
  - Yalnızca eğitim kümesindeki sorular (kume == "egitim"); doğrulama/test asla.
  - Hedef metin eğitimde "{çözüm}\\n</think>\\n\\nCevap: X" olacağından,
    çözümün sonundaki "Cevap: X" / "Doğru cevap X'dir." ifadeleri silinir (tekrarı önlemek için).
  - Satırlar sabit tohumla karıştırılır; 02_sft_egitim ilk 80 satırı değerlendirme için ayırır.

Qwen4 için ek kurallar
  - Düşünme tamamlanmış olmalı (bitis == "stop") ve en fazla 2000 token olmalı:
    öğrencinin değerlendirme bütçesi 2048 token.
  - "--ingilizce" talimatından kalan meta cümleler ("reason in English", "final line" …) silinir.
  - "high" ikinci turun kısa ve doğru çözümleri, ana dosyada olmayan sorular için eklenir.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

META = re.compile(r"(in English|final line|final answer line|thinking tags|last line|"
                  r"'Cevap: ?X'|\"Cevap: ?X\"|Cevap: X\b|I need to write|I'll write)", re.I)


def temizle(t):
    """Qwen4 düşünme metninden talimata atıf yapan meta cümleleri siler."""
    satirlar = []
    for satir in t.split("\n"):
        cumleler = re.split(r"(?<=[.!?])\s+", satir)
        satirlar.append(" ".join(c for c in cumleler if not META.search(c)))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(satirlar)).strip()


def jsonl_oku(f):
    return [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]


def yaz(df, f):
    df.to_json(f, orient="records", lines=True, force_ascii=False)
    print(f"{f.name}: {len(df)} örnek | {df.ders.value_counts().to_dict()}")


def anahtar(excel):
    a = pd.read_excel(excel, sheet_name="sorular")
    return a[["id", "ders", "gorsel", "kume"]]


def sft_tablosu(o, ana):
    """Ortak biçim: kaynak, id, ders, gorsel, cozum, cevap (karıştırılmış)."""
    o = o.merge(ana, on="id")
    assert (o.kume == "egitim").all(), "eğitim dışı soru var!"
    return pd.DataFrame(dict(kaynak=o.id.str.startswith("mebi").map({True: "mebi", False: "osym"}),
                             id=o.id, ders=o.ders, gorsel=o.gorsel, soru_metin=None,
                             cozum=o.cozum, cevap=o.cevap)).sample(frac=1, random_state=0)


def gemini_kisa(klasor, ana):
    o = pd.DataFrame(jsonl_oku(klasor / "agy_cozumler.jsonl"))
    o = o[o.ok].drop_duplicates("id", keep="last")
    o["cozum"] = o.cozum.str.replace(r"\s*Doğru cevap [A-E]['’]?d[ıi]r\.?\s*$", "", regex=True).str.strip()
    return sft_tablosu(o, ana)


def gemini_uzun(klasor, ana):
    rs = [r for d in ["fen", "mat", "sos", "tr"] for r in jsonl_oku(klasor / f"uzun_{d}.jsonl") if r.get("ok")]
    o = pd.DataFrame(rs).drop_duplicates("id", keep="last")
    o["cozum"] = o.cozum.str.strip().str.replace(r"\s*\**Cevap\s*:?\s*\**\s*[A-E]\W*$", "", regex=True).str.strip()
    return sft_tablosu(o, ana)


def qwen4(klasor, ana, maxdus=2000):
    def suz(rs, kaynak):
        d = pd.DataFrame(rs)
        d = d[(d.ok == True) & (d.bitis == "stop") & (d.dusunme_tok <= maxdus)].copy()
        d["dusunme"] = d.dusunme.map(temizle)
        d = d[d.dusunme.str.len() > 50]
        d["kaynak"] = kaynak
        return d
    low = suz(jsonl_oku(klasor / "qwen4_cozumler.jsonl"), "q4_low")
    assert set(low.id) <= set(ana[ana.kume == "egitim"].id), "eğitim dışı soru var!"
    low = low.sample(frac=1, random_state=0)
    yuksek = klasor / "qwen4_high_ikinci_tur.jsonl"
    if yuksek.exists():
        high = suz(jsonl_oku(yuksek), "q4_high")
        high = high[~high.id.isin(low.id)]
        low = pd.concat([low, high], ignore_index=True)
    return low


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", default=".", help="öğretmen çıktılarının bulunduğu klasör")
    ap.add_argument("--excel", default=str(Path.home() / "Desktop" / "tyt soruları" / "tyt_cevap_anahtari.xlsx"))
    ap.add_argument("--cikti", default=None, help="varsayılan: --klasor")
    a = ap.parse_args()
    k = Path(a.klasor)
    c = Path(a.cikti) if a.cikti else k
    ana = anahtar(a.excel)
    if (k / "agy_cozumler.jsonl").exists():
        yaz(gemini_kisa(k, ana), c / "sft_egitim.jsonl")
    if (k / "uzun_fen.jsonl").exists():
        yaz(gemini_uzun(k, ana), c / "sft_uzun.jsonl")
    if (k / "qwen4_cozumler.jsonl").exists():
        yaz(qwen4(k, ana), c / "sft_q4_son.jsonl")


if __name__ == "__main__":
    main()
