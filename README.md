# Uzaktan Algılama Görüntülerinde Derin Öğrenme Tabanlı Sahne Sınıflandırma

Uydu ve hava görüntülerinden oluşan 2 farklı veri setini (UC Merced, NWPU-RESISC45) 3 farklı model ile
karşılaştıran proje: sıfırdan eğitilen basit bir CNN (Kendi CNN modelim) ile ImageNet ağırlıklarıyla
ön eğitilmiş ResNet18 ve EfficientNet-B0 (transfer öğrenme).

**Ders:** Uygulamalı Yapay Zeka · Dr. Öğr. Üyesi Hayri İncekara
**Öğrenci:** Muhammed Çakıcı · 241230035
Yapay Zeka ve Makine Öğrenmesi Bölümü, Konya Teknik Üniversitesi

## Test sonuçları

Bütün değerler test kümesinde ölçülmüştür (UC Merced 420, NWPU-RESISC45 4.500 görüntü).
Precision, recall ve F1 macro ortalamadır.

| Veri seti | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| UC Merced | Kendi CNN | 44,05 | 42,12 | 44,05 | 40,49 |
| UC Merced | **ResNet18** | **91,90** | **92,59** | **91,90** | **92,00** |
| UC Merced | EfficientNet-B0 | 90,95 | 91,36 | 90,95 | 90,91 |
| NWPU-RESISC45 | Kendi CNN | 68,20 | 68,92 | 68,20 | 68,01 |
| NWPU-RESISC45 | ResNet18 | 82,58 | 82,75 | 82,58 | 82,54 |
| NWPU-RESISC45 | **EfficientNet-B0** | **83,33** | **83,57** | **83,33** | **83,28** |

- UC Merced'de en iyi model ResNet18, NWPU-RESISC45'te EfficientNet-B0.
- Transfer öğrenme, sıfırdan eğitilen modele göre doğruluğu UC Merced'de yaklaşık 48, NWPU'da 15 puan artırdı.
- Hataların çoğu görsel olarak benzer sınıflar arasında: yoğun/orta yerleşim, saray/kilise, sulak alan/göl.

## Veri setleri

| | UC Merced Land Use | NWPU-RESISC45 |
|---|---|---|
| Sınıf sayısı | 21 | 45 |
| Görüntü sayısı | 2.100 (sınıf başına 100) | 31.500 (sınıf başına 700) |
| Boyut | 256×256 RGB (.tif) | 256×256 RGB (.jpg) |
| Bölme (eğitim / doğrulama / test) | 1.680 / 420 / 420 | 21.600 / 5.400 / 4.500 |

Veri setleri boyutları nedeniyle depoya eklenmemiştir. İndirilip şu klasörlere konmalıdır:

```
data/ucmerced/Images/<sınıf>/...
data/nwpu/train/train/<sınıf>/...
data/nwpu/test/test/<sınıf>/...
```

Bölme `split-folders` ile `seed=42` kullanılarak yapılır ve `split_data/` klasörüne yazılır
(`notebooks/01_veri_analizi.ipynb`). NWPU'nun test kümesi veri setiyle hazır geldiği için ayrıca bölünmez.

## Yöntem

- **Ön işleme:** Tüm kümelerde 224×224 yeniden boyutlandırma ve ImageNet ortalama/std ile normalizasyon;
  yatay çevirme (p = 0,3) sadece eğitim kümesinde.
- **Modeller:**
  - Kendi CNN: 2 blok × (2 Conv 3×3 + ReLU + MaxPool), 32 → 64 filtre, AdaptiveAvgPool, Dropout 0,1, Linear 64 → C
    (66.933 / 68.493 parametre).
  - ResNet18 ve EfficientNet-B0: ImageNet ağırlıkları, gövde donuk, sadece son katman sınıf sayısına göre yeniden
    tanımlanıp eğitildi.
- **Eğitim:** 15 epoch, batch 16, Adam, öğrenme oranı 0,001, CrossEntropyLoss. Her epoch sonunda doğrulama kaybı
  en düşük olan ağırlık kaydedildi; test kümesi en sonda bir kez kullanıldı.
- **Donanım:** Google Colab (NVIDIA A100); EfficientNet-UC Merced modeli Apple M2 (MPS) üzerinde eğitildi.

## Klasör yapısı

```
notebooks/
  01_veri_analizi.ipynb      veri setlerinin bölünmesi ve analizi (Faz 1)
  02_modeller.ipynb          modeller, eğitim ve test değerlendirmesi
egitilmis_modeller/          eğitilmiş ağırlıklar (.pt) ve eğitim geçmişleri (.json) – depoda yok
grafikler/
  <veri seti>/<model>/       doğruluk/kayıp eğrileri, karışıklık matrisi, test tahminleri
  test_sonuclari.csv         6 modelin test metrikleri
slayt/                       Faz 1 sunumu, görselleri ve görsel üretme kodu
faz2/
  Muhammed_Cakici_241230035_Faz2_Rapor.pdf / .docx
  Muhammed_Cakici_241230035_Faz2_Sunum.pdf / .pptx
  gorseller/                 rapor ve sunum görselleri
  kod/faz2_gorseller.py      Faz 2 görsellerini kayıtlı sonuçlardan üreten betik
requirements.txt
```

## Çalıştırma

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Veri setlerini `data/` altına koyun.
2. `notebooks/01_veri_analizi.ipynb` ile veriyi bölün ve analiz edin.
3. `notebooks/02_modeller.ipynb` ile modelleri eğitin ve test kümesinde değerlendirin. Ağırlıklar
   `egitilmis_modeller/`, grafikler ve test sonuçları `grafikler/` klasörüne kaydedilir.
4. Faz 2 rapor ve sunum görsellerini üretmek için (proje klasörünün içinden):

```bash
python faz2/kod/faz2_gorseller.py
```
