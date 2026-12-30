# Türk İşaret Dili (TİD) Algılama

Kamera görüntüsünden Türk İşaret Dili harflerini ve kelimelerini tanıyan, farklı makine öğrenmesi ve derin öğrenme yaklaşımlarını deneyen bir proje.

## Projenin Amacı

Bu proje, işitme engelli bireylerin kullandığı Türk İşaret Dili hareketlerini makine öğrenmesi ve derin öğrenme yöntemleriyle tanıyarak, bir aracıya ihtiyaç duymadan iletişim kurmalarına yardımcı olmayı amaçlamaktadır.
Aynı zamanda algılanan işaretleri yazıya ve sese dönüştürerek işaret dili bilmeyen kişilerin de anlatılanları kolayca anlayabilmesini hedeflemektedir.

## Veri Seti ve Ön İşleme

- **Kelime tanıma (1D CNN):** AUTSL veri setinden 70 kelime. Her örnek 60 karedir; her karede MediaPipe ile çıkarılan sol el, sağ el ve vücut koordinatları (225 özellik) bulunur.
- **Harf tanıma (KNN, SVM):** Görüntülerden MediaPipe ile çıkarılan iki elin koordinatları (126 özellik).
- **Harf tanıma (YOLO):** YOLO formatında etiketlenmiş görüntüler.

## Denenen Modeller

| Model | Klasör | Tanıdığı | Girdi |
|---|---|---|---|
| KNN (k=3) | `KNN/` | Harfler | El koordinatları |
| SVM (RBF) | `SVM/` | Harfler | El koordinatları |
| YOLO | `YOLO/` | Harfler | Görüntü |
| BiLSTM | `BiLSTM/` | 11 kelime | Koordinat dizisi |
| 1D CNN | `CNN1D/` | 70 kelime | Koordinat dizisi (60 kare) |

Harf modelleri tek bir kareye bakarken, kelime modelleri hareketin zaman içindeki değişimini de değerlendirir.

## Kurulum

Python 3.11 ile:

```bash
git clone https://github.com/HasanTalha03/Turk-Isaret-Dili-Algilama.git
cd Turk-Isaret-Dili-Algilama
pip install mediapipe==0.10.21 tensorflow==2.18.1 tf-keras==2.18.0 "numpy<2" opencv-python==4.11.0.86 opencv-contrib-python==4.11.0.86 pygame gTTS pillow
```

Harf modelleri için ayrıca:

```bash
pip install scikit-learn pandas matplotlib seaborn ultralytics "numpy<2"
```

## Çalıştırma

1D CNN ile canlı tahmin (kamera ve sesli okuma için internet gerekir):

```bash
cd CNN1D
python 1d_CNN_TahminFinal.py
```

## Geliştirilebilecek Yönler

- Daha fazla kelime tanınması
- Harf ve kelime tanımanın tek uygulamada birleştirilmesi
- Tanınan kelimelerden dil bilgisine uygun cümleler kurulması

## İletişim

Hasan Talha Arslan · [LinkedIn](https://www.linkedin.com/in/hasan-talha-arslan-617a622b8/)
