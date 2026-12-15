"""
TYT eğitim sorularını Antigravity CLI (agy) + Gemini ile parti parti çözdürür.

Kullanım (terminal):
    python agy_ogretmen.py --dersler mat tr            # önce matematik ve Türkçe
    python agy_ogretmen.py --dersler fen sos --min-kota 20

- Sadece kume == "egitim" sorular gönderilir; doğrulama/test asla gönderilmez.
- Cevap anahtarı ajana verilmez; doğruluk burada kontrol edilir.
- Kesilirse tekrar çalıştır: çözülmüş sorular atlanır.
- Haftalık Gemini kotası --min-kota yüzdesinin altına inince durur.
"""
import argparse, json, re, shutil, subprocess, time
from pathlib import Path

import pandas as pd

ISTEM_KISA = ("Komut çalıştırma, klasörü listeleme. Şu görsel dosyalarını view_file aracıyla tek tek aç: {dosyalar}. "
         "Her biri bir TYT sorusu. Her birini Türkçe, adım adım ama öz biçimde (en fazla 250 kelime) çöz. "
         "Yanıtında yalnızca JSONL ver, her soru için bir satır: "
         "{{\"id\": \"<dosya adı, uzantısız>\", \"cozum\": \"<çözüm>\", \"cevap\": \"<A-E>\"}}. Başka hiçbir şey yazma.")

ISTEM_UZUN = ("Komut çalıştırma, klasörü listeleme. Şu görsel dosyalarını view_file aracıyla tek tek aç: {dosyalar}. "
         "Her biri bir TYT sorusu. Her soru için, soruyu kendi kendine düşünerek çözen bir öğrencinin iç sesi gibi Türkçe bir akıl yürütme yaz: "
         "1) Görseldeki soruyu ve verilen bilgileri (sayılar, metnin kilit cümleleri, şekildeki değerler) kendi cümlelerinle aktar ve sorunun tam olarak ne istediğini belirt. "
         "2) Çözüm yolunu planla, hesaplamaları ara adımlarıyla yap. "
         "3) Şıkları tek tek değerlendir, her birinin neden doğru ya da yanlış olduğunu kısaca gerekçelendir. "
         "4) Bulduğun sonucu bir kez daha kontrol et (ters işlem, yerine koyma ya da metne geri dönme). "
         "Cevabı en başta söyleme, karar akıl yürütmenin sonunda çıksın. Kolay sorularda kısa, zor sorularda daha uzun yaz (yaklaşık 200-700 kelime). "
         "Yanıtında yalnızca JSONL ver, her soru için tek satır: "
         "{{\"id\": \"<dosya adı, uzantısız>\", \"cozum\": \"<akıl yürütme; satır sonlarını \\\\n ile yaz>\", \"cevap\": \"<A-E>\"}}. Başka hiçbir şey yazma.")


def kota():
    """Gemini haftalık ve 5 saatlik kalan yüzdeyi döndürür."""
    out = subprocess.run(["agy", "usage"], capture_output=True, text=True).stdout
    hafta = re.search(r"Gemini Models\s+Weekly Limit Remaining\s+(\d+)%", out)
    bes = re.search(r"Gemini Models\s+Five Hour Limit Remaining\s+(\d+)%", out)
    return (int(hafta.group(1)) if hafta else None, int(bes.group(1)) if bes else None)


def cevaplari_ayikla(stream):
    """stream-json çıktısından son 'result' yanıtını alıp JSON satırlarını çıkarır."""
    yanit = ""
    for satir in stream.splitlines():
        if '"event":"result"' in satir:
            try:
                yanit = json.loads(satir)["result"].get("response", "")
            except Exception:
                pass
    kayitlar = []
    for satir in yanit.splitlines():
        satir = satir.strip().strip("`")
        if satir.startswith("{") and satir.endswith("}"):
            try:
                kayitlar.append(json.loads(satir)); continue
            except Exception:
                pass
    if kayitlar:
        return kayitlar, yanit
    for parca in re.findall(r"\{.*?\"cevap\"\s*:\s*\"[A-E]?\"\s*\}", yanit, flags=re.S):
        try:
            kayitlar.append(json.loads(parca))
        except Exception:
            continue
    return kayitlar, yanit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default=str(Path.home() / "Desktop" / "tyt soruları"))
    ap.add_argument("--is-klasoru", default=str(Path.home() / "Desktop" / "agy_is"))
    ap.add_argument("--cikti", default="agy_cozumler.jsonl")
    ap.add_argument("--model", default="gemini-4-neon-medium")
    ap.add_argument("--dersler", nargs="+", default=["mat", "tr", "fen", "sos"])
    ap.add_argument("--parti", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="deneme için ders başına soru sayısı")
    ap.add_argument("--istem", choices=["kisa", "uzun"], default="kisa")
    ap.add_argument("--min-kota", type=int, default=10, help="haftalık kota bu yüzdenin altına inince dur")
    a = ap.parse_args()

    veri, is_kl = Path(a.veri), Path(a.is_klasoru)
    df = pd.read_excel(veri / "tyt_cevap_anahtari.xlsx", sheet_name="sorular")
    egitim = df[(df.kume == "egitim") & df.cevap.notna()]
    anahtar = dict(zip(egitim.id, egitim.cevap))

    yapilan = set()
    if Path(a.cikti).exists():
        with open(a.cikti, encoding="utf-8") as f:
            yapilan = {json.loads(l)["id"] for l in f if l.strip()}

    sira = pd.concat([egitim[egitim.ders == d] for d in a.dersler])
    kalan = sira[~sira.id.isin(yapilan)]
    if a.limit:
        kalan = kalan.groupby("ders", sort=False).head(a.limit)
    print(f"Çözülecek: {len(kalan)} soru | dersler: {a.dersler}")

    n_parti = 0
    for i in range(0, len(kalan), a.parti):
        hafta, bes = kota()
        print(f"Kota: haftalık %{hafta}, 5 saatlik %{bes}")
        if hafta is not None and hafta < a.min_kota:
            print("Haftalık kota eşiğin altında, duruyorum."); break
        if bes is not None and bes < 5:
            print("5 saatlik kota bitti, 10 dk bekleyip tekrar kontrol ediyorum...")
            while (kota()[1] or 0) < 10:
                time.sleep(600)

        parti = kalan.iloc[i:i + a.parti]
        klasor = is_kl / f"parti_{n_parti:03d}"
        if klasor.exists():
            shutil.rmtree(klasor)
        klasor.mkdir(parents=True)
        for g in parti.gorsel:
            shutil.copy(veri / g, klasor / Path(g).name)
        dosyalar = " ".join(Path(g).name for g in parti.gorsel)

        t0 = time.time()
        p = subprocess.run(["agy", "-p", (ISTEM_UZUN if a.istem == "uzun" else ISTEM_KISA).format(dosyalar=dosyalar), "--model", a.model, "--mode", "plan",
                            "--output-format", "stream-json", "--effort", "medium", "--print-timeout", "30m"],
                           cwd=klasor, capture_output=True, text=True)
        (klasor / "ham_cikti.json").write_text(p.stdout, encoding="utf-8")
        cozumler, ham = cevaplari_ayikla(p.stdout)

        n_ok = 0
        with open(a.cikti, "a", encoding="utf-8") as f:
            for c in cozumler:
                cid = str(c.get("id", "")).strip()
                if cid not in anahtar:
                    continue
                ok = c.get("cevap") == anahtar[cid]
                n_ok += ok
                f.write(json.dumps(dict(id=cid, cozum=c.get("cozum", ""), cevap=c.get("cevap"), dogru=anahtar[cid],
                                        ok=ok, model=a.model, istem=a.istem), ensure_ascii=False) + "\n")
        print(f"Parti {n_parti}: {len(cozumler)}/{len(parti)} çözüm, {n_ok} doğru | {time.time()-t0:.0f} sn")
        n_parti += 1

    if Path(a.cikti).exists():
        s = pd.read_json(a.cikti, lines=True).merge(egitim[["id", "ders"]], on="id")
        print("\nToplam:", len(s), "| doğruluk:", round(s.ok.mean(), 3))
        print(s.groupby("ders").ok.agg(["count", "mean"]).round(3))


if __name__ == "__main__":
    main()
