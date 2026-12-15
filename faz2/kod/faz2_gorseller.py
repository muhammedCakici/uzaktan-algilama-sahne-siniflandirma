"""
Faz 2 raporu ve sunumu için sonuç görsellerini üretir.
Notebook'lara dokunmaz; sadece kaydedilmiş sonuçları okur:
  - egitilmis_modeller/<veri seti>/<model>/<model>_<veri seti>.json  (eğitim geçmişi)
  - grafikler/<veri seti>/<model>/test_tahminleri.json                (test tahminleri)
  - grafikler/test_sonuclari.csv                                       (test metrikleri)

Çalıştırma (proje klasörünün içinden):
    .venv/bin/python faz2/kod/faz2_gorseller.py
"""
import hashlib
import json
import random
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, cohen_kappa_score
from torch import nn
from torchvision.datasets import ImageFolder

PROJE = Path(".")
CIKTI = PROJE / "faz2/gorseller"
CIKTI.mkdir(parents=True, exist_ok=True)

# Faz 1 ile aynı renkler; modeller her grafikte aynı renkte gösterilir
MAVI, TURUNCU, YESIL_SU = "#2a78d6", "#eb6834", "#1baf7a"
KIRMIZI, YESIL = "#d93b3a", "#008300"
METIN, IKINCIL, IZGARA = "#0b0b0b", "#52514e", "#e4e3df"
LACIVERT = "#13293d"
DONUK, GIRIS = "#8a8984", "#36454f"

MODELLER = [("kendiModelim", "Kendi CNN"), ("resnet", "ResNet18"), ("efficientnet", "EfficientNet-B0")]
MODEL_RENK = {"kendiModelim": TURUNCU, "resnet": MAVI, "efficientnet": YESIL_SU}
VERI_SETLERI = [("ucmerced", "UC Merced"), ("nwpu", "NWPU-RESISC45")]
EN_IYI = {"ucmerced": "resnet", "nwpu": "efficientnet"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.edgecolor": IKINCIL,
    "axes.labelcolor": METIN,
    "xtick.color": IKINCIL,
    "ytick.color": IKINCIL,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 8.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def tr_sayi(x, basamak=1):
    return f"{x:.{basamak}f}".replace(".", ",")


def kaydet(fig, ad):
    fig.savefig(CIKTI / ad)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 0) Sonuçları oku
# ---------------------------------------------------------------------------
sonuc_tablosu = pd.read_csv(PROJE / "grafikler/test_sonuclari.csv")
siniflar = {ds: ImageFolder(PROJE / f"split_data/{ds}/test").classes for ds, _ in VERI_SETLERI}
test_kumeleri = {ds: ImageFolder(PROJE / f"split_data/{ds}/test") for ds, _ in VERI_SETLERI}
tahminler, gecmis = {}, {}
for ds, _ in VERI_SETLERI:
    for m, _ in MODELLER:
        tahminler[(ds, m)] = json.load(open(PROJE / f"grafikler/{ds}/{m}/test_tahminleri.json"))
        gecmis[(ds, m)] = json.load(open(PROJE / f"egitilmis_modeller/{ds}/{m}/{m}_{ds}.json"))

# rapor için özet sayılar (metinde kullanılan değerler buradan gelir)
ozet = {"test": {}, "egitim": {}, "sinif": {}, "parametre": {}}
for _, satir in sonuc_tablosu.iterrows():
    m, ds = satir["Model"].split("-")
    t = tahminler[(ds, m)]
    ozet["test"][f"{ds}/{m}"] = {k: float(satir[k]) for k in ["Accuracy", "Precision", "Recall", "F1"]}
    ozet["test"][f"{ds}/{m}"]["Kappa"] = float(cohen_kappa_score(t["gercek"], t["tahmin"]))
for (ds, m), v in gecmis.items():
    en_iyi = int(np.argmin(v["valid_loss"]))
    ozet["egitim"][f"{ds}/{m}"] = {
        "en_iyi_epoch": en_iyi + 1,
        "son_train_acc": v["train_acc"][-1], "son_valid_acc": v["valid_acc"][-1],
        "en_iyi_valid_acc": v["valid_acc"][en_iyi], "en_iyi_valid_loss": v["valid_loss"][en_iyi],
        "sure_sn": sum(v["süre"]), "epoch_sure_sn": float(np.mean(v["süre"])),
    }
for ds, _ in VERI_SETLERI:
    for m, _ in MODELLER:
        t = tahminler[(ds, m)]
        p, r, f, _ = precision_recall_fscore_support(t["gercek"], t["tahmin"], zero_division=0)
        sira = np.argsort(f)
        karisan = Counter((siniflar[ds][a], siniflar[ds][b]) for a, b in zip(t["gercek"], t["tahmin"]) if a != b)
        ozet["sinif"][f"{ds}/{m}"] = {
            "en_zor": [(siniflar[ds][i], float(f[i])) for i in sira[:6]],
            "en_kolay": [(siniflar[ds][i], float(f[i])) for i in sira[::-1][:6]],
            "en_cok_karisan": [(a, b, n) for (a, b), n in karisan.most_common(8)],
        }


# parametre sayıları (notebook'taki mimarilerle aynı)
class kendiModelim(nn.Module):
    def __init__(self, giris_boyutu, ara_boyut, cikis_boyutu):
        super().__init__()
        self.blok1 = nn.Sequential(nn.Conv2d(giris_boyutu, ara_boyut, 3, 1, 1), nn.ReLU(),
                                   nn.Conv2d(ara_boyut, ara_boyut, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.blok2 = nn.Sequential(nn.Conv2d(ara_boyut, ara_boyut * 2, 3, 1, 1), nn.ReLU(),
                                   nn.Conv2d(ara_boyut * 2, ara_boyut * 2, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.siniflandirici = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(0.1),
                                            nn.Linear(ara_boyut * 2, cikis_boyutu))

    def forward(self, X):
        return self.siniflandirici(self.blok2(self.blok1(X)))


def say(model):
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


for ds, _ in VERI_SETLERI:
    c = len(siniflar[ds])
    r = torchvision.models.resnet18(weights=None)
    for p in r.parameters():
        p.requires_grad = False
    r.fc = nn.Linear(512, c)
    e = torchvision.models.efficientnet_b0(weights=None)
    for p in e.features.parameters():
        p.requires_grad = False
    e.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(1280, c))
    ozet["parametre"][ds] = {"kendiModelim": say(kendiModelim(3, 32, c)), "resnet": say(r), "efficientnet": say(e)}


# veri sızıntısı kontrolü: eğitim-test kümeleri arasında birebir aynı görüntü var mı?
def kopya_kontrolu(ds, uzanti):
    hashler = {}
    for p in (PROJE / f"split_data/{ds}").glob(f"*/*/*{uzanti}"):
        hashler.setdefault(hashlib.md5(p.read_bytes()).hexdigest(), set()).add(p.parts[-3])
    gruplar = [b for b in hashler.values() if len(b) > 1]
    return {"egitim_test_ortak": sum(1 for b in gruplar if {"train", "test"} <= b),
            "egitim_dogrulama_ortak": sum(1 for b in gruplar if {"train", "val"} <= b),
            "dogrulama_test_ortak": sum(1 for b in gruplar if {"val", "test"} <= b),
            "benzersiz_goruntu": len(hashler)}


ozet["kopya_kontrolu"] = {"ucmerced": kopya_kontrolu("ucmerced", ".tif"), "nwpu": kopya_kontrolu("nwpu", ".jpg")}
json.dump(ozet, open(CIKTI / "faz2_ozet.json", "w"), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------------------
# 1) Genel iş akışı (pipeline)
# ---------------------------------------------------------------------------
ADIMLAR = [
    ("Veri setleri", "UC Merced: 21 sınıf, 2.100 görüntü\nNWPU-RESISC45: 45 sınıf, 31.500 görüntü", GIRIS,
     "UC Merced (21 sınıf)\nNWPU-RESISC45 (45 sınıf)"),
    ("Veri bölme", "split-folders, seed=42 · eğitim/doğrulama/test\nUCM 1.680/420/420 · NWPU 21.600/5.400/4.500", MAVI,
     "split-folders, seed=42\nUCM 1.680 / 420 / 420\nNWPU 21.600 / 5.400 / 4.500"),
    ("Veri analizi", "sınıf dağılımı, görüntü boyutu,\nRGB kanallar, örnek görüntüler", MAVI,
     "sınıf dağılımı, boyut,\nRGB kanallar, örnekler"),
    ("Ön işleme", "Resize 224×224, ToTensor, ImageNet Normalize\n(tüm kümeler) · yatay çevirme p=0,3 (eğitim)", MAVI,
     "Resize 224×224\nImageNet Normalize\nyatay çevirme p=0,3\n(sadece eğitim)"),
    ("Eğitim +\ndoğrulama", "3 model × 2 veri seti · 15 epoch · Adam · CE\nen düşük doğrulama kayıplı ağırlık kaydedilir", TURUNCU,
     "3 model × 2 veri seti\n15 epoch · Adam · CE\nen iyi ağırlık kaydı"),
    ("Test", "kaydedilen ağırlıklar, test kümesi (bir kez)\nAccuracy, Precision, Recall, F1, karışıklık m.", YESIL_SU,
     "test kümesi (bir kez)\nAccuracy, Precision,\nRecall, F1, karışıklık m."),
    ("Değerlendirme", "model ve veri seti karşılaştırması,\nhata analizi, literatür karşılaştırması", LACIVERT,
     "karşılaştırma,\nhata analizi,\nliteratür"),
]


def kutu(ax, x, y, w, h, metin, renk, yazi_rengi="white", boyut=6.4, kalin=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=renk, edgecolor="none"))
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", fontsize=boyut, color=yazi_rengi,
            fontweight="bold" if kalin else "normal", linespacing=1.25)


def ok(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=IKINCIL, lw=1.1))


# dikey sürüm (rapor sütunu)
fig, ax = plt.subplots(figsize=(3.45, 3.7))
ax.set_xlim(0, 10)
ax.set_ylim(0, len(ADIMLAR) * 1.4)
ax.axis("off")
for i, (baslik, detay, renk, _) in enumerate(ADIMLAR):
    y = (len(ADIMLAR) - 1 - i) * 1.4 + 0.15
    kutu(ax, 0.0, y, 3.3, 1.05, f"{i + 1}. {baslik}", renk, boyut=6.0, kalin=True)
    ax.text(3.5, y + 0.52, detay, ha="left", va="center", fontsize=5.0, color=METIN, linespacing=1.3)
    if i < len(ADIMLAR) - 1:
        ok(ax, 1.65, y - 0.02, 1.65, y - 0.33)
kaydet(fig, "pipeline_dikey.png")

# yatay sürüm (sunum)
fig, ax = plt.subplots(figsize=(13.0, 2.5))
ax.set_xlim(-0.08, 28)
ax.set_ylim(1.95, 5.3)
ax.axis("off")
w, bosluk = 3.55, 0.48
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
for i, (baslik, _, renk, kisa) in enumerate(ADIMLAR):
    x = i * (w + bosluk)
    kutu(ax, x, 3.6, w, 1.6, f"{i + 1}\n{baslik}", renk, boyut=10.5, kalin=True)
    ax.text(x + w / 2, 3.25, kisa, ha="center", va="top", fontsize=8.6, color=METIN, linespacing=1.35)
    if i < len(ADIMLAR) - 1:
        ok(ax, x + w + 0.03, 4.4, x + w + bosluk - 0.03, 4.4)
kaydet(fig, "pipeline_yatay.png")


# ---------------------------------------------------------------------------
# 2) Mimari şemaları
# ---------------------------------------------------------------------------
EGITILEN = TURUNCU
MIMARILER = {
    "kendiModelim": ("Kendi CNN modelim (sıfırdan eğitildi, 68 bin parametre)", [
        ("Giriş", "3×224×224", GIRIS),
        ("Conv 3×3, 32 + ReLU", "32×224×224", EGITILEN),
        ("Conv 3×3, 32 + ReLU", "32×224×224", EGITILEN),
        ("MaxPool 2×2", "32×112×112", EGITILEN),
        ("Conv 3×3, 64 + ReLU", "64×112×112", EGITILEN),
        ("Conv 3×3, 64 + ReLU", "64×112×112", EGITILEN),
        ("MaxPool 2×2", "64×56×56", EGITILEN),
        ("Global Avg Pool", "64×1×1", EGITILEN),
        ("Flatten + Dropout 0,1", "64", EGITILEN),
        ("Linear (çıkış)", "21 / 45 logit", EGITILEN),
    ]),
    "resnet": ("ResNet18 (ImageNet ağırlıkları, 11,2 milyon parametre)", [
        ("Giriş", "3×224×224", GIRIS),
        ("Conv 7×7 /2 + BN + ReLU", "64×112×112", DONUK),
        ("MaxPool 3×3, /2", "64×56×56", DONUK),
        ("layer1: 2 artık blok, 64", "64×56×56", DONUK),
        ("layer2: 2 artık blok, 128", "128×28×28", DONUK),
        ("layer3: 2 artık blok, 256", "256×14×14", DONUK),
        ("layer4: 2 artık blok, 512", "512×7×7", DONUK),
        ("Global Avg Pool", "512", DONUK),
        ("Yeni fc: Linear", "21 / 45 logit", EGITILEN),
    ]),
    "efficientnet": ("EfficientNet-B0 (ImageNet ağırlıkları, 4,0 milyon parametre)", [
        ("Giriş", "3×224×224", GIRIS),
        ("Conv 3×3 /2 + BN + SiLU", "32×112×112", DONUK),
        ("MBConv1 k3, 16", "16×112×112", DONUK),
        ("MBConv6 k3, 24 (×2)", "24×56×56", DONUK),
        ("MBConv6 k5, 40 (×2)", "40×28×28", DONUK),
        ("MBConv6 k3, 80 (×3)", "80×14×14", DONUK),
        ("MBConv6 k5, 112 (×3)", "112×14×14", DONUK),
        ("MBConv6 k5, 192 (×4)", "192×7×7", DONUK),
        ("MBConv6 k3, 320", "320×7×7", DONUK),
        ("Conv 1×1, 1280", "1280×7×7", DONUK),
        ("Global Avg Pool", "1280", DONUK),
        ("Dropout 0,1 + Linear", "21 / 45 logit", EGITILEN),
    ]),
}

# rapor: üç model yan yana dikey
fig, axes = plt.subplots(1, 3, figsize=(3.45, 4.6))
for ax, (anahtar, ad) in zip(axes, MODELLER):
    katmanlar = MIMARILER[anahtar][1]
    n = 12
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n)
    ax.axis("off")
    ax.set_title(ad, fontsize=6.8, pad=2)
    for i, (k, boyut, renk) in enumerate(katmanlar):
        y = n - 1 - i
        kutu(ax, 0.03, y + 0.15, 0.94, 0.74, f"{k}\n{boyut}", renk, boyut=4.5)
        if i < len(katmanlar) - 1:
            ok(ax, 0.5, y + 0.16, 0.5, y - 0.12)
fig.text(0.5, 0.0, "Turuncu: eğitilen katman   Gri: donuk (ImageNet ile önceden eğitilmiş)   Koyu: giriş",
         ha="center", fontsize=4.8, color=IKINCIL)
fig.subplots_adjust(wspace=0.05, left=0.005, right=0.995, top=0.955, bottom=0.03)
kaydet(fig, "mimariler_dikey.png")

# sunum: her model için yatay şema
for anahtar, _ in MODELLER:
    baslik, katmanlar = MIMARILER[anahtar]
    n = len(katmanlar)
    fig, ax = plt.subplots(figsize=(12.6, 1.75))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    gen, ara = 1.0, 0.22
    ax.set_xlim(-0.05, n * (gen + ara))
    ax.set_ylim(0, 1.3)
    ax.axis("off")
    for i, (k, boyut, renk) in enumerate(katmanlar):
        x = i * (gen + ara)
        kutu(ax, x, 0.15, gen, 1.0, "\n".join(textwrap.wrap(k, 12)) + f"\n\n{boyut}", renk,
             boyut=7.6 if n > 10 else 8.4)
        if i < n - 1:
            ok(ax, x + gen + 0.01, 0.65, x + gen + ara - 0.01, 0.65)
    kaydet(fig, f"mimari_{anahtar}.png")


# ---------------------------------------------------------------------------
# 3) Eğitim / doğrulama eğrileri
# ---------------------------------------------------------------------------
def egitim_egrileri(figsize, yazi, dosya):
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    for satir, (ds, ds_ad) in enumerate(VERI_SETLERI):
        for sutun, (anahtar, ad) in enumerate([("acc", "Doğruluk"), ("loss", "Kayıp (CE)")]):
            ax = axes[satir, sutun]
            for m, _ in MODELLER:
                v = gecmis[(ds, m)]
                ep = np.arange(1, len(v[f"train_{anahtar}"]) + 1)
                ax.plot(ep, v[f"train_{anahtar}"], color=MODEL_RENK[m], lw=1.0, ls="--", alpha=0.85)
                ax.plot(ep, v[f"valid_{anahtar}"], color=MODEL_RENK[m], lw=1.6)
            ax.set_title(f"{ds_ad} – {ad}", loc="left", fontsize=yazi + 0.5)
            ax.set_xlabel("Epoch", fontsize=yazi)
            ax.set_xticks([1, 5, 10, 15])
            ax.tick_params(labelsize=yazi - 0.5)
            ax.yaxis.grid(True, color=IZGARA, linewidth=0.7)
            ax.set_axisbelow(True)
            if anahtar == "acc":
                ax.set_ylim(0, 1.02)
    model_el = [Line2D([0], [0], color=MODEL_RENK[m], lw=2, label=ad) for m, ad in MODELLER]
    stil_el = [Line2D([0], [0], color=IKINCIL, lw=1.6, label="Doğrulama"),
               Line2D([0], [0], color=IKINCIL, lw=1.0, ls="--", label="Eğitim")]
    fig.legend(handles=model_el + stil_el, loc="upper center", ncols=5, frameon=False, fontsize=yazi,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.2, w_pad=1.5)
    kaydet(fig, dosya)


egitim_egrileri((3.45, 3.5), 5.8, "egitim_egrileri.png")
egitim_egrileri((12.0, 5.4), 10.5, "egitim_egrileri_sunum.png")


# ---------------------------------------------------------------------------
# 4) Test sonuçları
# ---------------------------------------------------------------------------
def test_degeri(ds, m, metrik):
    return ozet["test"][f"{ds}/{m}"][metrik] * 100


# rapor: veri setine göre doğruluk ve F1
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95), sharey=True)
for ax, metrik in zip(axes, ["Accuracy", "F1"]):
    x = np.arange(len(VERI_SETLERI))
    gen = 0.26
    for j, (m, ad) in enumerate(MODELLER):
        degerler = [test_degeri(ds, m, metrik) for ds, _ in VERI_SETLERI]
        cub = ax.bar(x + (j - 1) * (gen + 0.02), degerler, width=gen, color=MODEL_RENK[m], label=ad)
        for c, v in zip(cub, degerler):
            ax.text(c.get_x() + c.get_width() / 2, v + 1.5, tr_sayi(v), ha="center", fontsize=4.6, color=METIN)
    ax.set_xticks(x, [ad for _, ad in VERI_SETLERI], fontsize=5.8)
    ax.set_title("Doğruluk (%)" if metrik == "Accuracy" else "Makro F1 (%)", fontsize=6.5, loc="left")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="y", labelsize=5.5)
    ax.yaxis.grid(True, color=IZGARA, linewidth=0.7)
    ax.set_axisbelow(True)
cizgiler, isimler = axes[0].get_legend_handles_labels()
fig.legend(cizgiler, isimler, loc="upper center", ncols=3, frameon=False, fontsize=5.8, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1)
kaydet(fig, "test_sonuclari.png")

# sunum: 4 metrik, iki veri seti
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3), sharey=True)
metrikler = ["Accuracy", "Precision", "Recall", "F1"]
for ax, (ds, ds_ad) in zip(axes, VERI_SETLERI):
    x = np.arange(len(metrikler))
    gen = 0.26
    for j, (m, ad) in enumerate(MODELLER):
        degerler = [test_degeri(ds, m, k) for k in metrikler]
        cub = ax.bar(x + (j - 1) * (gen + 0.02), degerler, width=gen, color=MODEL_RENK[m], label=ad)
        for c, v in zip(cub, degerler):
            ax.text(c.get_x() + c.get_width() / 2, v + 1.2, tr_sayi(v), ha="center", fontsize=8.5, color=METIN)
    ax.set_xticks(x, ["Accuracy", "Precision (makro)", "Recall (makro)", "F1 (makro)"], fontsize=10)
    ax.set_title(f"{ds_ad} – test kümesi ({len(test_kumeleri[ds])} görüntü)", loc="left", fontsize=12)
    ax.set_ylim(0, 106)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.yaxis.grid(True, color=IZGARA, linewidth=0.7)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Skor (%)", fontsize=10.5)
cizgiler, isimler = axes[0].get_legend_handles_labels()
fig.legend(cizgiler, isimler, loc="upper center", ncols=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=2)
kaydet(fig, "test_metrikleri_sunum.png")

# sunum: sadece test doğruluğu (slayttaki 5,0 × 1,9 inçlik alana göre)
fig, ax = plt.subplots(figsize=(5.0, 1.9))
x = np.arange(len(VERI_SETLERI))
gen = 0.24
for j, (m, ad) in enumerate(MODELLER):
    degerler = [test_degeri(ds, m, "Accuracy") for ds, _ in VERI_SETLERI]
    cub = ax.bar(x + (j - 1) * (gen + 0.02), degerler, width=gen, color=MODEL_RENK[m], label=ad)
    for c, v in zip(cub, degerler):
        ax.text(c.get_x() + c.get_width() / 2, v + 2, tr_sayi(v), ha="center", fontsize=8, color=METIN)
ax.set_xticks(x, [ad for _, ad in VERI_SETLERI], fontsize=8.5)
ax.set_title("Test doğruluğu (%)", loc="left", fontsize=9)
ax.set_ylim(0, 110)
ax.set_yticks([0, 25, 50, 75, 100])
ax.tick_params(axis="y", labelsize=7.5)
ax.yaxis.grid(True, color=IZGARA, linewidth=0.7)
ax.set_axisbelow(True)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
fig.tight_layout()
kaydet(fig, "test_dogrulugu_sunum.png")


# ---------------------------------------------------------------------------
# 5) Karışıklık matrisleri (her veri setinde en başarılı model)
# ---------------------------------------------------------------------------
def karisiklik(ds, m, figsize, yazi, sayi_yazi, dosya):
    t = tahminler[(ds, m)]
    adlar = [s.replace("_", " ") for s in siniflar[ds]]
    matris = confusion_matrix(t["gercek"], t["tahmin"], labels=range(len(adlar)))
    oran = matris / matris.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    if sayi_yazi:
        for i in range(len(adlar)):
            for j in range(len(adlar)):
                if matris[i, j] > 0:
                    ax.text(j, i, matris[i, j], ha="center", va="center", fontsize=sayi_yazi,
                            color="white" if oran[i, j] > 0.5 else METIN)
    ax.set_xticks(range(len(adlar)), adlar, rotation=90, fontsize=yazi)
    ax.set_yticks(range(len(adlar)), adlar, fontsize=yazi)
    ax.set_xlabel("Tahmin edilen sınıf", fontsize=yazi + 1.5)
    ax.set_ylabel("Gerçek sınıf", fontsize=yazi + 1.5)
    ax.tick_params(length=0)
    for k in ax.spines.values():
        k.set_visible(False)
    kaydet(fig, dosya)


karisiklik("ucmerced", "resnet", (3.45, 3.45), 4.6, 4.2, "cm_ucmerced_resnet.png")
karisiklik("nwpu", "efficientnet", (3.45, 3.45), 3.3, None, "cm_nwpu_efficientnet.png")
karisiklik("ucmerced", "resnet", (6.2, 6.2), 7.5, 7, "cm_ucmerced_resnet_sunum.png")
karisiklik("nwpu", "efficientnet", (6.2, 6.2), 5.6, None, "cm_nwpu_efficientnet_sunum.png")


# ---------------------------------------------------------------------------
# 6) Doğru ve yanlış tahmin örnekleri (en başarılı modeller)
# ---------------------------------------------------------------------------
def ornek_sec(ds, m, n_dogru, n_yanlis):
    t = tahminler[(ds, m)]
    g, p = t["gercek"], t["tahmin"]
    rastgele = random.Random(42)
    dogrular = [i for i in range(len(g)) if g[i] == p[i]]
    secilen = rastgele.sample(dogrular, n_dogru)
    # yanlışlar: en çok karışan sınıf çiftlerinden birer örnek
    karisan = Counter((g[i], p[i]) for i in range(len(g)) if g[i] != p[i])
    for (a, b), _ in karisan.most_common():
        if len(secilen) == n_dogru + n_yanlis:
            break
        if any(g[i] == a for i in secilen[n_dogru:]):
            continue
        secilen.append(next(i for i in range(len(g)) if g[i] == a and p[i] == b))
    return secilen


def ornekler(n_dogru, n_yanlis, figsize, yazi, dosya):
    n = n_dogru + n_yanlis
    fig, axes = plt.subplots(2, n, figsize=figsize)
    for satir, (ds, ds_ad) in enumerate(VERI_SETLERI):
        m = EN_IYI[ds]
        t = tahminler[(ds, m)]
        model_ad = dict(MODELLER)[m]
        for ax, i in zip(axes[satir], ornek_sec(ds, m, n_dogru, n_yanlis)):
            yol = test_kumeleri[ds].samples[i][0]
            g, p = siniflar[ds][t["gercek"][i]], siniflar[ds][t["tahmin"][i]]
            ax.imshow(Image.open(yol).convert("RGB").resize((256, 256)))
            ax.set_xticks([])
            ax.set_yticks([])
            renk = YESIL if g == p else KIRMIZI
            for k in ax.spines.values():
                k.set_visible(True)
                k.set_color(renk)
                k.set_linewidth(2.2)
            isaret = "✓" if g == p else "✗"
            ax.set_title(f"{isaret} G: {g.replace('_', ' ')}\nT: {p.replace('_', ' ')}", fontsize=yazi, color=renk,
                         pad=2, linespacing=1.1, fontweight="normal")
        axes[satir, 0].set_ylabel(f"{ds_ad}\n({model_ad})", fontsize=yazi + 0.5, color=METIN)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    kaydet(fig, dosya)


ornekler(2, 2, (3.45, 2.5), 4.5, "ornek_tahminler.png")
ornekler(3, 3, (12.4, 4.9), 9.5, "ornek_tahminler_sunum.png")


# ---------------------------------------------------------------------------
# 7) Sınıf bazında F1 (en başarılı modeller) - sunum
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
for ax, (ds, ds_ad) in zip(axes, VERI_SETLERI):
    m = EN_IYI[ds]
    t = tahminler[(ds, m)]
    _, _, f, _ = precision_recall_fscore_support(t["gercek"], t["tahmin"], zero_division=0)
    sira = np.argsort(f)
    secilen = list(sira[:8]) + list(sira[-4:])
    adlar = [siniflar[ds][i].replace("_", " ") for i in secilen]
    degerler = [f[i] * 100 for i in secilen]
    renkler = [KIRMIZI if k < 8 else YESIL for k in range(len(secilen))]
    y = np.arange(len(secilen))[::-1]
    ax.barh(y, degerler, color=renkler, height=0.62)
    for yy, v in zip(y, degerler):
        ax.text(v + 1, yy, tr_sayi(v), va="center", fontsize=9, color=METIN)
    ax.set_yticks(y, adlar, fontsize=9.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("F1 (%)", fontsize=10)
    ax.set_title(f"{ds_ad} – {dict(MODELLER)[m]}: en zor 8 ve en kolay 4 sınıf", loc="left", fontsize=11)
    ax.xaxis.grid(True, color=IZGARA, linewidth=0.7)
    ax.set_axisbelow(True)
fig.tight_layout(w_pad=3)
kaydet(fig, "sinif_f1_sunum.png")


# ---------------------------------------------------------------------------
# 8) Rapor için veri örnekleri ve ön işleme adımları (Faz 1 görsellerinin tek sütunluk sürümü)
# ---------------------------------------------------------------------------
from torchvision import transforms

ORNEK_SINIFLAR = {
    "ucmerced": ["denseresidential", "mediumresidential", "sparseresidential", "airplane", "harbor", "freeway"],
    "nwpu": ["palace", "church", "tennis_court", "airport", "circular_farmland", "sea_ice"],
}
fig, axes = plt.subplots(2, 6, figsize=(3.45, 1.62))
for satir, (ds, ds_ad) in enumerate(VERI_SETLERI):
    for sutun, sinif in enumerate(ORNEK_SINIFLAR[ds]):
        ax = axes[satir, sutun]
        yol = sorted((PROJE / f"split_data/{ds}/train/{sinif}").iterdir())[2]
        ax.imshow(Image.open(yol).convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
        for k in ax.spines.values():
            k.set_visible(False)
        ad = "\n".join(textwrap.wrap(sinif.replace("residential", " residential").replace("_", " "), 11))
        ax.set_title(ad, fontsize=4.6, fontweight="normal", color=METIN, pad=1.5, linespacing=0.95)
    axes[satir, 0].set_ylabel(ds_ad.replace("-", "-\n"), fontsize=5, color=METIN, labelpad=2)
fig.subplots_adjust(left=0.07, right=1, top=0.87, bottom=0, wspace=0.06, hspace=0.34)
kaydet(fig, "veri_ornekleri.png")

ornek_yol = sorted((PROJE / "split_data/ucmerced/train/airplane").iterdir())[3]
orijinal = Image.open(ornek_yol).convert("RGB")
boyutlu = transforms.Resize((224, 224))(orijinal)
cevrilmis = transforms.RandomHorizontalFlip(p=1.0)(boyutlu)
tensor = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(transforms.ToTensor()(cevrilmis))
t = tensor.permute(1, 2, 0).numpy()
t_gorsel = (t - t.min()) / (t.max() - t.min())
fig, axes = plt.subplots(1, 4, figsize=(3.45, 1.12))
basliklar = [f"1) Orijinal\n{orijinal.size[0]}×{orijinal.size[1]}, 0–255",
             "2) Resize\n224×224",
             "3) Yatay çevirme\n(sadece eğitim, p=0,3)",
             f"4) ToTensor+Normalize\n{tensor.min():.2f} … {tensor.max():.2f}".replace(".", ",").replace(",,,", "…")]
for ax, img, b in zip(axes, [orijinal, boyutlu, cevrilmis, t_gorsel], basliklar):
    ax.imshow(img)
    ax.set_title(b, fontsize=4.6, fontweight="normal", color=METIN, pad=2, linespacing=1.0)
    ax.axis("off")
fig.subplots_adjust(left=0, right=1, top=0.78, bottom=0, wspace=0.08)
kaydet(fig, "on_isleme_rapor.png")

print(json.dumps({k: ozet[k] for k in ["parametre", "kopya_kontrolu"]}, ensure_ascii=False))
print("Görseller kaydedildi:", sorted(p.name for p in CIKTI.glob("*.png")))
