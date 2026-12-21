# BaretAsist – Model Sonuçları (özet)

Tüm sayılar bu projede yapılan gerçek eğitim ve test çalıştırmalarından alınmıştır. Ayrıntılı
açıklamalar: `documentation/PROJE_RAPORU.md` (Soru 2 ve Soru 3). Ham değerler bu klasördeki JSON/CSV
dosyalarındadır.

## Model sürümleri

| Sürüm | Eğitim | Dosya |
|---|---|---|
| Temel | YOLOv8n, ön-eğitimsiz (sıfırdan), Hard Hat Workers, 12 epoch | `model/weights/baseline_scratch.pt` |
| v1 | YOLOv8n, COCO ağırlıklarından, Hard Hat Workers, 12 epoch (1 sa 56 dk, CPU) | `model/weights/best_v1.pt` |
| **v2 (son model)** | v1'den ince ayar, Hard Hat Workers + HardHat-Vest v3 alt kümesi (5.155 görsel, CC0), 6 epoch (1 sa 58 dk, CPU) | `model/weights/best.pt`, `best.onnx` |

Test kümeleri: **test_v1** = Hard Hat Workers testi (750 şantiye görseli) · **test_yeni** = ek veriden
ayrılan 1.031 görsel (yakın plan ve sınıf ortamında baretsiz kişiler, farklı şantiyeler).

## Ana sonuçlar

| Test kümesi | Model | Precision | Recall | mAP50 | mAP50-95 | Baretsiz recall* | Baretsiz→baretli* |
|---|---|---|---|---|---|---|---|
| test_v1 | Temel (sıfırdan) | 0,854 | 0,691 | 0,788 | 0,455 | 0,691 | %1,7 |
| test_v1 | v1 | 0,911 | 0,861 | 0,921 | 0,586 | 0,863 | %1,3 |
| test_v1 | **v2** | 0,916 | 0,840 | 0,911 | 0,575 | 0,859 | %1,3 |
| test_yeni | v1 | 0,825 | 0,593 | 0,642 | 0,309 | 0,346 | 57 kişi |
| test_yeni | **v2** | 0,868 | 0,767 | **0,832** | **0,457** | **0,688** | **17 kişi** |

\* güven ≥ 0,35, IoU ≥ 0,5

- **Transfer öğrenme** (temel → v1): aynı veri ve sürede mAP50 +13,3 puan. Grafik: `baseline_karsilastirma.png`
- **Ek veri** (v1 → v2): yeni dağılımda mAP50 +19 puan, baretsiz yakalama iki katı; şantiye kümesinde
  −1,1 puan. Grafik: `v1_v2_karsilastirma.png`, örnekler: `v1_v2_ornekler.jpg`

![v1 ve v2](v1_v2_karsilastirma.png)

## Son model (v2), test_v1 ayrıntıları

| Sınıf | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| helmet (baretli) | 0,934 | 0,836 | 0,922 | 0,583 |
| head (baretsiz) | 0,898 | 0,844 | 0,899 | 0,567 |

Karışıklık matrisi (güven ≥ 0,35): `confusion_matrix_conf035.png`

| | Gerçek: baretli | Gerçek: baretsiz | Gerçek: arka plan |
|---|---|---|---|
| Tahmin: baretli | 2.444 | 12 | 192 |
| Tahmin: baretsiz | 22 | 777 | 71 |
| Kaçırıldı | 423 | 116 | – |

Görsel düzeyinde ihlal tespiti: doğruluk %94,4, recall %87,1, precision %83,4.
Sayıların tam eşleştiği görsel oranı %56,5; görsel başına ortalama sayım hatası 0,87 kişi.

## Hataların dağılımı (v2)

En büyük hata kaynağı nesne ölçeğidir: 20 pikselden küçük başlarda baretli recall 0,65, baretsiz
recall 0,75; orta ve büyük başlarda 0,89–0,94. Karanlık sahnelerde recall 0,75 civarı.
Grafik: `condition_analysis.png`. Açıklanabilirlik (Grad-CAM): `gradcam_panel.jpg`.

## "Kontrol edin" bandı (uygulamanın karar kuralı)

Güveni 0,55'in altındaki baretli tespitler "güvenli" sayılmaz, turuncu "Kontrol edin" olarak
gösterilir. Eşik doğrulama kümesinde seçildi. Etkisi (v2): yanlış "güvenli" görseller test_v1'de
18/603'ten 8/396'ya, test_yeni'de 6/342'den 2/272'ye düştü. Bedel: doğru baretlilerin %8–9'u kontrole
düşüyor. Grafik: `threshold_analysis.png`.

## ONNX

`model/weights/best.onnx` (v2, 12,7 MB) 750 test görselinde PyTorch ile aynı tespitleri verdi
(3.518/3.518 kutu, en büyük fark 0,0003 piksel). Mobil uygulamanın "Bu cihazda" modu bu dosyayı kullanır.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `metrics_test.json` | v2, test_v1 metrikleri ve sayım doğruluğu |
| `v1_v2_comparison.json` | v1 ve v2, iki test kümesi |
| `baseline_comparison.json` | temel model ve v1 |
| `threshold_analysis.json` | "kontrol edin" eşiği (doğrulamada seçim, testte sonuç) |
| `condition_analysis.json` | koşullara göre recall |
| `export_report.json` | ONNX giriş/çıkış tanımı ve doğrulama |
| `data_quality.json`, `dataset_report.json` | veri kalitesi ve veri seti analizi |
| `egitim_kayitlari.csv`, `egitim_kayitlari_v2.csv` | epoch bazında kayıplar ve metrikler |
| `e2e_results.json`, `ondevice_results.json`, `performance.json` | uygulama testleri |
| `error_analysis/`, `predictions/`, `gradcam/`, `screenshots/` | görsel sonuçlar |
