"""Rapor grafikleri (IEEE sütun genişliği). Çalıştır: python grafikler.py -> figures/*.pdf"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})
GRI, GRI_K, MAVI, YESIL, IZGARA = "#B9B7AE", "#7F7D76", "#2F6FD0", "#3E9B5B", "#E6E5E0"
OUT = os.path.dirname(os.path.abspath(__file__))
f = lambda v: f"{v:.1f}".replace(".", ",")

# 1) Köprü (waterfall): base tek örnek -> XGB-B
adimlar = [("+ SFT", 4.0), ("+ DPO", 2.9), ("+ DPO\nçoğunluk (4 iz)", 2.5), ("+ 3 üye\nçoğunluk (12 iz)", 4.4), ("+ XGB-B\nağırlıklı oy", 3.6)]
bas, oracle = 63.0, 96.4
fig, ax = plt.subplots(figsize=(7.16, 2.6))
x, run = 0, bas
ax.bar(x, bas, width=0.62, color=GRI, zorder=2); ax.text(x, bas + 1.2, f(bas), ha="center", va="bottom", fontweight="bold")
etiket = ["Base\n(tek örnek)"]
for ad, v in adimlar:
    x += 1
    ax.plot([x - 1 + 0.31, x - 0.31], [run, run], color=GRI_K, lw=0.6, ls=":", zorder=1)
    ax.bar(x, v, bottom=run, width=0.62, color=YESIL, alpha=0.75, zorder=2)
    run = round(run + v, 1)
    ax.text(x, run + 1.2, "+" + f(v), ha="center", va="bottom")
    etiket.append(ad)
x += 1
ax.plot([x - 1 + 0.31, x - 0.31], [run, run], color=GRI_K, lw=0.6, ls=":", zorder=1)
ax.bar(x, run, width=0.62, color=GRI, zorder=2); ax.text(x, run + 1.2, f(run), ha="center", va="bottom", fontweight="bold")
etiket.append("Topluluk\n(XGB-B)")
ax.axhline(oracle, color=GRI_K, lw=0.7, ls="--", zorder=1)
ax.text(x + 0.35, oracle + 1.2, f"Oracle (12 izden biri doğru): {f(oracle)}", ha="right", va="bottom", fontsize=7, color=GRI_K)
ax.set_xticks(range(len(etiket))); ax.set_xticklabels(etiket)
ax.set_ylim(0, 105); ax.set_ylabel("Test doğruluğu (%)")
ax.yaxis.grid(True, color=IZGARA, lw=0.6, zorder=0); ax.set_axisbelow(True)
for x0, x1, ad, top in [(1, 2, "Eğitim: +6,9", 6.9), (3, 5, "Topluluk: +10,5", 10.5)]:
    ax.annotate("", xy=(x0 - 0.31, -24), xytext=(x1 + 0.31, -24), xycoords=("data", "data"),
                arrowprops=dict(arrowstyle="-", color=GRI_K, lw=0.6), annotation_clip=False)
    ax.text((x0 + x1) / 2, -31, ad, ha="center", va="top", fontweight="bold", fontsize=7.5, clip_on=False)
fig.subplots_adjust(bottom=0.30, top=0.97, left=0.07, right=0.99)
fig.savefig(f"{OUT}/kopru.pdf"); plt.close(fig)

# 2) Ders kırılımı
dersler = ["Fen", "Matematik", "Sosyal", "Türkçe"]
seri = [("Base", [81.9, 42.5, 80.5, 63.1], GRI, 0.45), ("Qwen4-SFT", [85.6, 55.3, 77.0, 63.1], GRI, 0.75),
        ("DPO", [87.5, 57.5, 80.0, 67.2], GRI_K, 0.9), ("Topluluk (XGB-B)", [95.0, 71.2, 92.0, 75.0], MAVI, 1.0)]
fig, ax = plt.subplots(figsize=(3.5, 2.35))
bw = 0.2
for k, (ad, vs, c, a) in enumerate(seri):
    xs = [i + (k - 1.5) * bw for i in range(4)]
    ax.bar(xs, vs, width=bw * 0.92, color=c, alpha=a, label=ad, zorder=2)
    for xx, v in zip(xs, vs):
        ax.text(xx, v + 1, f(v), ha="center", va="bottom", fontsize=5.3, rotation=90,
                fontweight="bold" if k == 3 else "normal")
ax.set_xticks(range(4)); ax.set_xticklabels(dersler)
ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Test doğruluğu (%)")
ax.yaxis.grid(True, color=IZGARA, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), handlelength=1.2, columnspacing=1)
fig.subplots_adjust(bottom=0.11, top=0.85, left=0.14, right=0.99)
fig.savefig(f"{OUT}/ders.pdf"); plt.close(fig)

# 3) Anlaşma dilimleri
dil = ["≤ %50", "%50–75", "%75–99", "Oy birliği"]; pay = [23.2, 24.4, 23.2, 29.2]
maj = [55.2, 60.7, 87.9, 98.6]; xgb = [65.5, 65.6, 87.9, 98.6]
fig, ax = plt.subplots(figsize=(3.5, 2.2))
bw = 0.36
ax.bar([i - bw / 2 for i in range(4)], maj, width=bw * 0.92, color=GRI, label="Çoğunluk oyu (12 iz)", zorder=2)
ax.bar([i + bw / 2 for i in range(4)], xgb, width=bw * 0.92, color=MAVI, label="Topluluk (XGB-B)", zorder=2)
for i in range(4):
    ax.text(i - bw / 2, maj[i] + 1, f(maj[i]), ha="center", va="bottom", fontsize=6.3, color=GRI_K)
    ax.text(i + bw / 2, xgb[i] + 1, f(xgb[i]), ha="center", va="bottom", fontsize=6.3, fontweight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels([f"{d}\n(%{f(p)})" for d, p in zip(dil, pay)])
ax.set_ylim(0, 110); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Test doğruluğu (%)")
ax.set_xlabel("En sık cevabı veren izlerin payı (parantez içinde: soruların payı)", labelpad=2)
ax.yaxis.grid(True, color=IZGARA, lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1.2)
fig.subplots_adjust(bottom=0.25, top=0.89, left=0.14, right=0.99)
fig.savefig(f"{OUT}/anlasma.pdf"); plt.close(fig)
print("ok")
