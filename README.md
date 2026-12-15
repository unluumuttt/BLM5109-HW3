# TYT Ensembles: Qwen3.5-4B'nin SFT, DPO ve Yörünge Tabanlı Toplulukla İyileştirilmesi

Kolektif Öğrenme 2026/1 – Ödev 3 (Yıldız Teknik Üniversitesi)

**Qwen3.5-4B'nin 2025–2026 TYT sorularındaki doğruluğu %63,0'dan %80,4'e çıktı** (250 test sorusu): 6,9 puan eğitimden (SFT + DPO), 10,5 puan topluluktan (ensemble). Topluluk, en iyi tek modelin çoğunluk oyundan +8,0 puan iyi: %95 bootstrap güven aralığı [+3,2, +12,8], McNemar p = 0,001.

**Tam rapor (IEEE biçimi):** [`rapor/rapor.pdf`](rapor/rapor.pdf) · LaTeX kaynağı: [`rapor/latex/`](rapor/latex/)

![Test doğruluğunun 63,0'dan 80,4'e çıkışı](figures/kopru.png)

---

## Görev

Qwen/Qwen3.5-4B'yi en az 1000 soruyla eğitip 2025 ve 2026 TYT sorularındaki başarısını artırmak; çözümün bir aşamasında topluluk (ensemble) kullanmak.

| Küme | Kaynak | Soru |
|---|---|---|
| Eğitim | ÖSYM TYT 2017–2022 + MEBİ YKS Denemeleri 9–15 | 1624 |
| Doğrulama | ÖSYM TYT 2023–2024 | 250 |
| Test | ÖSYM TYT 2025–2026 | 250 |

Bütün model, checkpoint ve yöntem seçimleri doğrulama kümesinde yapıldı. Test kümesinin cevap anahtarı yalnızca en sonda, bir kez puanlama için kullanıldı.

## Yöntem

![Topluluk akışı](figures/akis.png)

1. **Darboğazın tespiti.** Düşünme modu açık base modelde izlerin %82'si 2048 token'lık bütçede kesiliyor. Bütçe içinde biten izler %96,8, kesilenler %57,3 doğru. Bütçeyi 4096'ya çıkarmak kesilmeyi yalnızca %64'e indirdi, doğrulukta anlamlı fark yaratmadı (McNemar p ≈ 0,8). Hedef bu yüzden "bütçe içinde biten düşünme" oldu.
2. **SFT (bilgi damıtma).** Öğretmen: Qwen4-35B-A3B (MoE), İngilizce düşünme, effort "low". Doğru, tamamlanmış ve ≤2000 token'lık izlerden 1320 örnek. Öğrenciye LoRA (r = 16, α = 32, parametrelerin %0,67'si), 2 epoch. Kesilme %85 → %26, test 63,0 → 67,0.
3. **On-policy DPO.** Base'in en az bir kez yanıldığı 846 soruyu SFT modeli 4'er kez çözdü. Aynı sorunun doğru (tercih edilen) ve yanlış (reddedilen) izlerinden 445 çift kuruldu. β = 0,1, 50. adım (1. epoch sonu) seçildi. Test 67,0 → 69,9.
4. **Topluluk.** Base, SFT modeli ve DPO, doğrulama ve test sorularının her birini 4'er kez çözdü (soru başına 12 iz). Her izden 29 öznitelik çıkarıldı: düşünme boyunca token entropisi ve logprob istatistikleri (yörünge), cevap anındaki A–E olasılıkları, ders ve üye. Doğrulamada eğitilen tek bir XGBoost her iz için P(doğru) tahmin ediyor; her cevabın puanı, o cevabı veren izlerin P(doğru) toplamı.

## Sonuçlar

| Yöntem | Doğrulama | Test |
|---|---|---|
| Tek örnek: base / SFT / DPO | 62,7 / 69,9 / 72,1 | 63,0 / 67,0 / 69,9 |
| DPO çoğunluk oyu (4 iz) | 76,8 | 72,4 |
| 3 üye çoğunluk oyu (12 iz) | 78,0 | 76,8 |
| Basit kural: tamamlanmış iz × 2 | 80,0 | 79,2 |
| **XGB-B güven ağırlıklı oy (seçilen)** | **82,0** | **80,4** |
| Oracle (12 izden biri doğru) | 94,8 | 96,4 |

<p float="left">
  <img src="figures/ders.png" width="49%" alt="Ders kırılımı" />
  <img src="figures/anlasma.png" width="49%" alt="Anlaşma dilimine göre doğruluk" />
</p>

## Ana bulgular

1. **Küçük bir düşünen modelde darboğaz bilgi değil, düşünme bütçesi.** SFT'nin kazancı büyük ölçüde düşünmeyi kısaltmaktan geldi; matematik 42,5'ten 55,3'e çıktı.
2. **Öğretmende doğruluktan önemli olan öğrenilebilirlik.** Gemini %99 doğruydu, ama Türkçe ve "sonradan yazılmış" açıklamalarıyla SFT çöktü (doğrulama 38,8 / 46,4). Qwen4 %88 doğruydu, ama aynı aileden ve İngilizce gerçek düşünme izleriyle SFT başarılı oldu (69,9).
3. **Topluluk kazancı çeşitlilikten ve anlaşmazlık anlarından geliyor.** En zayıf üye olan base, DPO ile en düşük hata korelasyonuna sahip (0,45). XGB-B'nin bütün kazancı, izlerin anlaşamadığı sorulardan geliyor (≤ %50 anlaşmada 55,2 → 65,5).

## Repo yapısı

```
├── README.md
├── rapor/
│   ├── rapor.pdf                   tam rapor (IEEE)
│   └── latex/                      main.tex + figures/ (Overleaf: pdfLaTeX)
├── figures/                        README grafikleri
├── src/
│   ├── tyt_ortak.py                ortak ayarlar: veri, istem, vLLM değerlendirme (bütçe zorlaması), LoRA, birleştirme
│   ├── ensemble_xgb.py             yörünge öznitelikleri, XGBoost topluluğu, anlamlılık / çeşitlilik / anlaşma analizleri
│   └── ozellikler_99.py            99 yörünge özniteliği ve ablasyon
├── notebooks/
│   ├── 01_degerlendirme.ipynb      bütün vLLM koşuları (base, SFT, DPO)
│   ├── 02_sft_egitim.ipynb         SFT (LoRA)
│   ├── 03_dpo_egitim.ipynb         on-policy DPO
│   ├── 04_ensemble.ipynb           topluluk ve ablasyonlar (GPU gerekmez)
│   └── 05_analiz_grafikler.ipynb   tablolar ve grafikler (GPU gerekmez)
└── ogretmen/
    ├── agy_ogretmen.py             Gemini öğretmen (Antigravity CLI)
    ├── qwen4_ogretmen.py           Qwen4-35B-A3B öğretmen (yerel OpenAI uyumlu sunucu)
    └── ogretmen_verisi_hazirla.py  öğretmen çıktıları → SFT eğitim dosyaları
```

## Çalıştırma

Notebook'lar Google Colab için yazıldı (L4 ya da A100; 04 ve 05 CPU'da çalışır).

1. `src/` içindeki üç modülü ve `notebooks/` klasörünü Drive'da `Colab Notebooks/` altına koy. Yollar `src/tyt_ortak.py` içinde tek yerde tanımlı (`KOK`, `OUT`, `SFT_VERI`, `GORSEL`).
2. Soru görsellerini ve cevap anahtarını aşağıdaki **Veri** bölümüne göre hazırla.
3. Sırayla: base değerlendirme (01) → öğretmen üretimi (`ogretmen/`) → SFT (02) → SFT değerlendirme ve DPO örneklemesi (01) → DPO (03) → DPO değerlendirme (01) → topluluk (04) → grafikler (05).

```bash
pip install -r requirements.txt
# vLLM: Qwen3.5 desteği için nightly sürüm
pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly
```

## Veri

**Soru görselleri ve kitapçıklar bu repoda yer almaz.** ÖSYM soruların bütün haklarını saklı tutar; MEBİ deneme kitabı da ticari olmayan kullanım koşuluyla yayımlanmıştır.

- **ÖSYM TYT 2017–2026:** Temel soru kitapçıkları ve cevap anahtarları [osym.gov.tr](https://www.osym.gov.tr) adresinde yayımlanıyor.
- **MEBİ YKS Denemeleri TYT (2. Cilt, Deneme 9–15):** Millî Eğitim Bakanlığı.

Kodun beklediği biçim: her soru ayrı bir PNG ve bir cevap anahtarı dosyası (`tyt_cevap_anahtari.xlsx`, `sorular` sayfası). Sütunlar: `id`, `yil`, `kaynak`, `ders`, `alt_ders`, `no`, `gorsel`, `cevap`, `kume` (`egitim` / `dogrulama` / `test`). Soru kimlikleri `{yıl}_{ders}_{no}` biçiminde (ör. `2024_mat_07`); MEBİ soruları `mebi_d{deneme}_{ders}_{no}`.

Model ağırlıkları, LoRA adaptörleri ve iz dosyaları (`*_ozn.pkl`) boyutları nedeniyle repoda yok.

## Lisans

Kod MIT lisansıyla yayımlanmıştır (bkz. [`LICENSE`](LICENSE)). Rapor ve grafikler yazara aittir; sınav soruları ilgili kurumların mülkiyetindedir.
