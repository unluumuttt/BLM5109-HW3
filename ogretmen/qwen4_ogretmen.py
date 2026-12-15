"""Qwen4-35B-A3B (Basalt, yerel OpenAI API) ile TYT egitim sorularini cozdurur.
Kullanim (deneme):  python qwen4_ogretmen.py --kok "<tyt soruları klasörü>" --url http://localhost:11434/v1 --limit 20
Tam kosu:           python qwen4_ogretmen.py --kok "<tyt soruları klasörü>" --url http://localhost:11434/v1
Yeniden calistirinca bitenleri atlar; hata alanlar sonraki calistirmada tekrar denenir.
"""
import argparse, base64, json, os, re, time
import concurrent.futures as cf
import pandas as pd
from openai import OpenAI

SORU = "Soruyu çöz. Son satıra yalnızca 'Cevap: X' yaz (X ∈ A–E)."
SISTEM_EN = "Always do your internal reasoning (thinking) in English, even if the question is in Turkish."
EK_EN = "\n\nThink step by step in English. The final line must be exactly 'Cevap: X'."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kok", required=True, help="'tyt soruları' klasoru (Excel + gorseller)")
    ap.add_argument("--url", default="http://localhost:11434/v1")
    ap.add_argument("--cikti", default="qwen4_cozumler.jsonl")
    ap.add_argument("--effort", default="low", help="reasoning_effort: low / high / yok (parametre gonderilmez)")
    ap.add_argument("--par", type=int, default=8, help="paralel istek sayisi (OLLAMA_NUM_PARALLEL ile ayni)")
    ap.add_argument("--maxtok", type=int, default=6000)
    ap.add_argument("--limit", type=int, default=0, help="deneme icin ilk N soru")
    ap.add_argument("--ingilizce", action="store_true", help="ogretmenden Ingilizce dusunmesini iste")
    a = ap.parse_args()

    cl = OpenAI(base_url=a.url, api_key="yerel", timeout=1800)
    ms = [m.id for m in cl.models.list().data]
    model = next((m for m in ms if "qwen4" in m.lower()), ms[0])
    print("model:", model, "| effort:", a.effort, "| paralel:", a.par)

    ana = pd.read_excel(os.path.join(a.kok, "tyt_cevap_anahtari.xlsx"), sheet_name="sorular")
    ana = ana[(ana.kume == "egitim") & ana.cevap.notna()].sample(frac=1, random_state=0)
    idx = {}
    for d, _, fs in os.walk(a.kok):
        for f in fs:
            if f.lower().endswith(".png"):
                idx[f] = os.path.join(d, f)
    ana["yol"] = ana.gorsel.map(lambda g: idx.get(os.path.basename(str(g))))

    bitti = set()
    if os.path.exists(a.cikti):
        for l in open(a.cikti, encoding="utf-8"):
            try:
                bitti.add(json.loads(l)["id"])
            except Exception:
                pass
    isler = ana[~ana.id.isin(bitti) & ana.yol.notna()]
    if a.limit:
        isler = isler.head(a.limit)
    print(f"cozulecek: {len(isler)} | zaten bitti: {len(bitti)} | gorseli bulunamayan: {ana.yol.isna().sum()}")

    def coz(r):
        b64 = base64.b64encode(open(r.yol, "rb").read()).decode()
        t0, hata = time.time(), ""
        for _ in range(3):
            try:
                res = cl.chat.completions.create(
                    model=model, max_tokens=a.maxtok, temperature=0.6, top_p=0.95,
                    messages=([{"role": "system", "content": SISTEM_EN}] if a.ingilizce else []) + [
                        {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                        {"type": "text", "text": SORU + (EK_EN if a.ingilizce else "")}]}],
                    extra_body=({} if a.effort == "yok" else {"reasoning_effort": a.effort}))
                break
            except Exception as e:
                hata = str(e)
                time.sleep(5)
        else:
            return dict(id=r.id, hata=hata)
        m = res.choices[0].message
        ek = m.model_extra or {}
        dus = getattr(m, "reasoning_content", None) or ek.get("reasoning_content") or ek.get("reasoning") or ""
        ic = m.content or ""
        if not dus and "</think>" in ic:
            dus, ic = ic.split("</think>", 1)
            dus = dus.replace("<think>", "")
        bul = re.findall(r"Cevap\s*[:：]\s*\**\(?([A-E])\b", ic) or re.findall(r"\b([A-E])\b", ic[-20:])
        cev = bul[-1] if bul else None
        tok = getattr(res.usage, "completion_tokens", None) if res.usage else None
        return dict(id=r.id, ders=r.ders, dusunme=dus.strip(), icerik=ic.strip(), cevap=cev,
                    dogru=r.cevap, ok=bool(cev == r.cevap), bitis=res.choices[0].finish_reason,
                    tok=tok, sure=round(time.time() - t0, 1),
                    effort=a.effort, ingilizce=a.ingilizce)

    n = ok = toks = 0
    T = time.time()
    with open(a.cikti, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(a.par) as ex:
        for fut in cf.as_completed([ex.submit(coz, r) for r in isler.itertuples()]):
            k = fut.result()
            if "hata" in k:
                print("HATA", k["id"], k["hata"][:150])
                continue
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            ok += k["ok"]
            toks += k["tok"] or 0
            if n % 10 == 0 or n == len(isler):
                dk = (time.time() - T) / 60
                print(f"{n}/{len(isler)} | dogru {ok / n:.3f} | ort token {toks / n:.0f} | "
                      f"{n / dk:.1f} soru/dk | {toks / dk / 60:.0f} token/sn")

    d = [json.loads(l) for l in open(a.cikti, encoding="utf-8")]
    en = sum(len(re.findall(r"\b(the|and|so|we|is|let)\b", k.get("dusunme", "").lower())) for k in d) / max(len(d), 1)
    tr = sum(len(re.findall(r"\b(ve|bir|bu|için|ile|olarak)\b", k.get("dusunme", "").lower())) for k in d) / max(len(d), 1)
    print("Bitti. Dusunme metni bos gelen:", sum(1 for k in d if not k.get("dusunme")),
          f"| Ingilizce kelime/iz: {en:.1f} | Turkce kelime/iz: {tr:.1f}")


if __name__ == "__main__":
    main()
