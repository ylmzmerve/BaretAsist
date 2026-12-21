# BaretAsist – Test Raporu

Testlerin hepsi bu projede gerçekten çalıştırıldı. Ham çıktılar `results/` klasöründedir.
Test ortamı: Linux, 2 vCPU, GPU yok, Python 3.13, Ultralytics 8.4, PyTorch 2.15 (yalnızca CPU), ONNX Runtime 1.23, Node.js 22, Expo SDK 58, Chrome (Playwright).

| # | Test | Nasıl yapıldı | Sonuç |
|---|---|---|---|
| 1 | Veri seti analizi | `inspect_dataset.py`: 5000 görsel, 5000 XML, eşleşme, bozuk dosya, geçersiz kutu kontrolü | ✅ 5000/5000 eşleşti, 0 bozuk görsel, 0 XML hatası, 0 sınır dışı kutu |
| 2 | Veri seti dönüşümü | `pytest dataset/tests` (5 test). Formül, kırpma, 200 rastgele görselde XML ↔ YOLO birebir karşılaştırma, sınıf karışmaması | ✅ 5/5 geçti |
| 3 | Veri sızıntısı | Bölmeler arasında ortak dosya yok. Hiçbir test görselinin eğitimde yakın kopyası yok (dHash, Hamming ≤ 6) | ✅ 0 sızıntı (98 yakın-kopya grubu tek bölümde tutuldu); v2 ek verisinde v1 doğrulama/test ile yakın kopya olan 23 görsel ve aynı kaynaktan 3.191 görsel çıkarıldı, 58 grubun hiçbiri bölümler arasına yayılmadı |
| 4 | Model yükleme | `test_model_loads`: best.pt yüklendi, sınıflar `helmet` ve `head`, `/health` → `model_loaded: true` | ✅ |
| 5 | Model tahmini | `evaluate.py` ve `compare_v1_v2.py`: test_v1 (750) ve test_yeni (1.031) görsellerinde tahmin ve gerçek etiketle karşılaştırma | ✅ v2: test_v1 mAP50 0,911, test_yeni mAP50 0,832 (v1: 0,921 / 0,642) |
| 6 | Backend API | `pytest backend/tests` (14 test; "kontrol edin" kuralı, eşiğin gerçek modelde uygulanması ve uygulamanın `/app` adresinde doğru dosya türleriyle sunulması dahil) | ✅ 14/14 geçti |
| 7 | Görsel yükleme | 3 gerçek görsel `POST /predict` ile yüklendi; kutuların görsel sınırları içinde olduğu, güven skorları ve dönen JPEG'in boyutu kontrol edildi | ✅ |
| 8 | Sayım doğruluğu (iç tutarlılık) | API'deki baretli/baretsiz/kontrol edin/toplam sayılar, tespit listesiyle ve modelin doğrudan tahminiyle aynı mı? Uyum oranı formülü doğru mu? | ✅ 3/3 görselde birebir aynı |
| 9 | Sayım doğruluğu (gerçek etikete göre) | Test kümesinin tamamında tahmin edilen sayılar gerçek etiketlerle karşılaştırıldı | ⚠️ Görsellerin %59,2'sinde sayılar tam eşleşti, görsel başına ortalama hata 0,81 kişi |
| 10 | Hatalı dosya yükleme | Boş dosya → 400, .txt → 415, bozuk JPEG → 422, 10 MB'tan büyük → 413, dosya alanı yok → 422, model yok → 503 | ✅ Hepsi doğru kodu döndürdü |
| 11 | Mobil uygulama ↔ backend bağlantısı | `tests/e2e_test.py`: canlı uvicorn sunucusu başlatıldı. Uygulamanın **kendi** `src/api.ts` istemcisi derlenip sunucuya 3 görsel gönderdi, sağlık kontrolü yaptı ve hata mesajlarını aldı | ✅ Geçti (ayrıntı aşağıda) |
| 12 | Mobil uygulama derlemesi | `npx tsc --noEmit` (tip kontrolü) ve `npx expo export --platform android` (paketleme) | ✅ Hatasız |
| 13 | Arayüz akışı (tarayıcıda, telefon boyutu) | `tests/ui_screenshots.py`: aynı React Native kodunun web derlemesi 390×844 pencerede açıldı. Ana ekran → bağlantı testi → galeriden seçim → analiz → sonuç (ihlal ve güvenli) → sunucu kapalıyken hata akışı Playwright ile tıklanarak izlendi | ✅ 9 ekran görüntüsü alındı, JavaScript hatası yok (`results/screenshots/`) |
| 14 | Bellek ve süre | 30 gerçek `/predict` isteği; sunucu süreci bellek kullanımı (RSS) ölçüldü | ✅ Ortanca 48 ms gidiş-dönüş; RSS 810 → 822 MB, sızıntı yok (`results/performance.json`) |
| 15 | ONNX dışa aktarma doğrulaması | `model/export.py`: v2 ONNX modeli Ultralytics olmadan (onnxruntime + elle yazılmış ön/son işleme) 750 test görselinde PyTorch ile karşılaştırıldı | ✅ 750/750 görselde aynı sayılar, 3.518/3.518 kutu eşleşti, en büyük fark 0,0003 px (`results/export_report.json`) |
| 16 | Kamera ile çekim | Kod (`launchCameraAsync`, kamera izni, izin reddi mesajı) tip kontrolünden ve Android paketlemesinden geçti | ⚠️ Gerçek kamerayla denenmedi (tarayıcıda/sunucuda kamera yok) |
| 17 | Cihaz modu (sunucusuz) | `tests/ondevice_test.py`: backend kapalı; web/PWA derlemesi bir alt klasörden sunuldu ve telefon boyutunda açıldı. 11 görsel (3 örnek + 7 rastgele test görseli + 4032×3024 telefon fotoğrafı) arayüzden analiz edildi; ekrandaki sayılar ("kontrol edin" dahil) PyTorch sonuçlarıyla karşılaştırıldı | ✅ 11/11 aynı sayılar, sayfa hatası yok, dış sunucuya istek yok (`results/ondevice_results.json`) |
| 18 | Yayın ortamında cihaz modu | Yayınlanan sayfa, yayın ortamının güvenlik kısıtlamaları (CSP, sandbox) altında açıldı; görsel yüklenip analiz edildi | ✅ WebAssembly ve model çalıştı; 5 kişi / 2 baretli / 3 baretsiz örneği ve 3 kişi / 1 baretli / 2 "kontrol edin" örneği PyTorch ile aynı |
| 19 | Expo Go paketleri | `npx expo export --platform ios` ve `android` | ✅ Hatasız; cihaz modu kodu yalnızca web paketinde |
| 20 | "Kontrol edin" eşiği | `model/threshold_analysis.py`: eşik doğrulama kümesinde seçildi, test kümesinde bir kez raporlandı | ✅ Yanlış "güvenli" görsel 18/609 → 4/382; ayrıntı rapor 3.6 |
| 21 | Gerçek iPhone'da cihaz modu | Proje sahibi, yayınlanan sayfayı iPhone Safari'de açıp bir fotoğraf analiz etti | ✅ Model telefonda çalıştı (145 ms). Yakın plan selfie'de bir kişi yanlışlıkla "baretli" (0,51) çıktı → "kontrol edin" bandı eklendi (test 20) ve model v2 eğitildi (3.1) |
| 22 | Sunucu modu, telefon senaryosu | `tests/server_mode_web_test.py`: sunucu `0.0.0.0` üzerinde başlatıldı; uygulama makinenin **ağ IP adresiyle** telefon boyutunda açıldı (telefonun yapacağı gibi) | ✅ Uygulama sunucuyu kendiliğinden buldu ve "Sunucuda" moduna geçti; 3/3 görselde `/predict` isteği gitti ve sayılar PyTorch ile aynı; telefona model indirilmedi; sunucu kapatılınca "Sunucuya ulaşılamadı" mesajı gösterildi (`results/server_mode_results.json`) |
| 23 | Sunucu modu, gerçek telefonda | README'deki "Telefonda sunucu bağlantısıyla çalıştırma" adımları | ⚠️ Proje sahibinin Windows bilgisayarı ve iPhone'u ile denenmeli (bu ortamda telefon yok) |
| 24 | Expo Go ile gerçek telefonda sunucu modu | – | ⚠️ Denenmedi; sunucu modu için tarayıcı yolu (test 22–23) yeterli |

## Uçtan uca test ayrıntısı (3 farklı görsel, model v2)

| Görsel | Sahne | Gerçek (baretli / baretsiz) | API sonucu (baretli / baretsiz) | Uyum | Durum | Yanıt süresi |
|---|---|---|---|---|---|---|
| hard_hat_workers1043 | Herkes baretli | 4 / 0 | 4 / 0 | %100 | güvenli | 70 ms |
| hard_hat_workers1108 | Karışık | 2 / 3 | 2 / 3 | %40 | ihlal | 69 ms |
| hard_hat_workers4732 | Kalabalık | 14 / 10 | 12 / 4 + 1 kontrol edin | %70,6 | ihlal | 84 ms |

İlk iki görselde sayılar gerçek etiketle tam eşleşti. Kalabalık görselde 6 baretsiz kişi
kaçırıldı. Bu, modelin bilinen zayıf noktasıdır: küçük ve kalabalık başlar. Sistem yine de
ihlali doğru biçimde "ihlal" olarak raporladı.

Uygulamanın kullanıcıya göstereceği hata mesajları da test edildi:
- Yanlış dosya türü: "Desteklenmeyen dosya türü. jpg, png, webp veya bmp yükleyin." (415)
- Bozuk görsel: "Görsel çözümlenemedi; dosya bozuk veya görsel değil." (422)
- Sunucu kapalı: "Sunucuya ulaşılamadı. Telefon ile bilgisayar aynı Wi-Fi ağında mı ve sunucu adresi doğru mu?"

## Test edilemeyen veya kısmen test edilen noktalar

- **Gerçek telefon:** Cihaz modu gerçek bir iPhone'da (Safari) denendi ve çalıştı (test 21).
  Sunucu modu, telefonun bağlanacağı biçimde (ağ IP'siyle) otomatik test edildi (test 22); gerçek
  telefon ve Windows bilgisayarla denemesi proje sahibine kaldı (test 23). iPhone'da sistematik hız ve
  bellek ölçümü yapılmadı; uygulamada görülen tahmin süresi 145 ms'dir.
- **React Native'e özgü yükleme biçimi:** Telefonda görsel `{uri, name, type}` nesnesiyle
  gönderilir. Node.js'te bu biçim taklit edilemediği için uçtan uca test istemcinin web dalını
  (Blob) kullandı. İki dal da aynı uç noktaya, aynı `file` alanıyla gönderir.
- **Veri seti dışı fotoğraflar:** Telefonla farklı açılardan çekilmiş gerçek şantiye fotoğrafları
  ile sistematik bir test yapılmadı. Başarının bu fotoğraflarda test kümesindeki kadar yüksek
  olacağı varsayılmamalıdır.

## Testleri tekrar çalıştırma

```bash
cd backend && python -m pytest -v
cd .. && python -m pytest dataset/tests -v     # dataset/raw ve dataset/yolo gerekli
python tests/e2e_test.py                        # Node.js ve mobile/node_modules gerekli (cd mobile && npm install)
python model/evaluate.py                        # dataset/yolo gerekli
python model/export.py                          # ONNX doğrulaması (dataset/yolo yoksa örnek görsellerle)
python tests/ui_screenshots.py --web webdist    # web derlemesi, Playwright ve Chrome gerekli
```
