# dataset/

Ham veri ve dönüştürülmüş görseller boyutları nedeniyle (~1,3 GB) ZIP'e eklenmedi.

| Yol | İçerik | ZIP'te |
|---|---|---|
| `raw/images`, `raw/annotations` | Kaggle'dan indirilen özgün veri | Hayır |
| `yolo/images`, `yolo/labels` | Dönüştürülmüş YOLO verisi | Hayır (script ile yeniden üretilir) |
| `yolo/data.yaml` | YOLO yapılandırması | Evet |
| `yolo/split_report.json` | Bölme istatistikleri ve sızıntı kontrolü | Evet |
| `yolo/split_members.json` | Hangi görselin hangi bölümde olduğu (tekrarlanabilirlik) | Evet |
| `scripts/` | İnceleme ve dönüşüm kodları | Evet |
| `tests/` | Dönüşüm ve sızıntı testleri | Evet |

Yeniden üretmek için veri setini https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection
adresinden indirip `raw/` klasörüne çıkarın, ardından proje kökünden şunu çalıştırın:

    python dataset/scripts/convert_voc_to_yolo.py --raw dataset/raw --out dataset/yolo

Sabit tohum (42) sayesinde aynı bölme yeniden oluşur.

**Model v2 verisi (`yolo_v2/`, ZIP'te yok):** Kaggle `muhammetzahitaydn/hardhat-vest-dataset-v3` (CC0)
ZIP'i indirilip `python dataset/scripts/build_v2_dataset.py --zip <zip>` ile üretilir. ZIP'te yalnızca
`yolo_v2/data.yaml`, `yolo_v2/data_test_yeni.yaml` ve `yolo_v2/build_report.json` vardır.
