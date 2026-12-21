# BaretAsist – İş Güvenliği Baret Tespiti

YOLOv8n ile şantiye fotoğraflarındaki çalışanların baret takıp takmadığını tespit eden sistem.
Son model **v2**: Hard Hat Workers ile eğitilen v1'e, yakın plan ve şantiye dışı baretsiz kişileri
içeren ek bir CC0 veriyle ince ayar yapıldı (ayrıntı: proje raporu 1.2, 3.1).
Proje üç parçadan oluşur: eğitilmiş model, FastAPI backend ve React Native (Expo) mobil uygulama.

| Kutu rengi | Sınıf | Anlamı |
|---|---|---|
| 🟩 Yeşil | `helmet` | Baret takan kişi |
| 🟥 Kırmızı | `head` | Baret takmayan kişi |
| 🟧 Turuncu | `helmet`, güven < 0,55 | Model emin değil: "Kontrol edin" (güvenli sayılmaz) |

- **Proje raporu (değerlendirme formunun 4 sorusuna ve 20 ölçütüne göre):** [`documentation/PROJE_RAPORU.md`](documentation/PROJE_RAPORU.md)
- **Sonuçların özeti:** [`results/SONUCLAR.md`](results/SONUCLAR.md)
- **Test raporu:** [`documentation/TEST_RAPORU.md`](documentation/TEST_RAPORU.md)

---

## Klasör yapısı

```
BaretAsist/
├── dataset/          veri inceleme, kalite analizi, VOC→YOLO dönüşümü + testleri (ham veri ZIP'te yok)
├── model/            train, evaluate, predict, export (ONNX), condition_analysis, explain_gradcam,
│                     compare_v1_v2, threshold_analysis, train_colab.ipynb,
│                     weights/best.pt (v2), best.onnx (v2), best_v1.pt, baseline_scratch.pt
├── backend/          FastAPI uygulaması + testleri
├── mobile/           Expo uygulaması (galeri + kamera)
├── tests/            uçtan uca test, ekran görüntüsü/performans testi
├── results/          metrikler, grafikler, örnek tahminler, hata analizi, Grad-CAM, ekran görüntüleri
└── documentation/    proje raporu, test raporu
```

## Telefonda sunucu bağlantısıyla çalıştırma (sunum için önerilen, Windows + iPhone/Android)

Bilgisayar sunucu olur; telefon tarayıcıdan bağlanır, fotoğraf analiz için bilgisayardaki FastAPI
sunucusuna gönderilir. **Yalnızca Python gerekir** (Node.js ve Expo Go gerekmez): uygulamanın derlenmiş
hâli `backend/web_app` klasöründe hazırdır ve sunucu onu kendisi sunar.

1. **Python 3.12** kurun (python.org; kurulumda **"Add python.exe to PATH"** işaretli olsun).
   ZIP'i `C:\BaretAsist` gibi Türkçe karakter ve boşluk içermeyen bir klasöre çıkarın.
2. PowerShell'de:
   ```
   cd C:\BaretAsist\backend
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
   - `activate` "running scripts is disabled" derse önce: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
   - Windows Güvenlik Duvarı sorarsa **Özel ağlar** için izin verin.
   - Ekranda `Model yüklendi` ve `Mobil uygulama: telefonda http://<...>:8000` satırları görünür. Pencere açık kalsın.
3. Bilgisayarın IP adresini bulun: yeni bir PowerShell'de `ipconfig` → Wi-Fi bölümündeki **IPv4 Adresi** (ör. `192.168.1.35`).
4. Telefonu **aynı Wi-Fi ağına** bağlayın ve Safari/Chrome'da **`http://192.168.1.35:8000`** adresini açın.
5. Uygulama açılır, sunucuyu kendisi bulur: **"Sunucuda"** seçili gelir, sunucu adresi dolu olur.
   **Bağlantıyı Test Et** → yeşil "Bağlantı başarılı, model hazır." → **Görsel Seç** → **Analiz Et**.

**Sunumda en garantili yol:** okul ağları cihazların birbirini görmesini çoğu zaman engeller. Telefonda
**Kişisel Erişim Noktası**'nı açın, bilgisayarı bu ağa bağlayın, `ipconfig` ile yeni IP'yi alın
(genelde `172.20.10.x`) ve telefonda `http://172.20.10.x:8000` adresini açın.

Uygulamada **"Bu cihazda"** seçeneğine geçilirse aynı sayfa modeli telefonun kendisinde de çalıştırabilir
(bkz. bölüm 3). Böylece sunumda iki mod yan yana gösterilebilir.

## Hızlı başlangıç (yalnızca uygulamayı çalıştırmak için)

Eğitilmiş model (`model/weights/best.pt`) ZIP'in içindedir. Uygulamayı çalıştırmak için veri
setini indirmeniz gerekmez.

### 1. Backend

Gereken: Python 3.10 veya üzeri.

```bash
cd backend
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Tarayıcıda `http://localhost:8000` uygulamayı, `http://localhost:8000/docs` API arayüzünü açar.
- `http://localhost:8000/docs` adresinde Swagger arayüzünde `POST /predict` ile görsel yükleyip deneyebilirsiniz.
- `http://localhost:8000/health` adresi `"model_loaded": true` döndürmelidir.
- Bilgisayarınızın yerel IP adresini öğrenin. Windows'ta `ipconfig` (IPv4 Adresi), macOS/Linux'ta `ifconfig` veya `ip a`. Örnek: `192.168.1.35`.
- Windows Güvenlik Duvarı sorarsa Python'a **özel ağ** izni verin. Telefonun 8000 portuna ulaşabilmesi için bu gerekli.

### 2. Mobil uygulama

Gereken: Node.js 20 veya üzeri ve telefonda **Expo Go** uygulaması (Play Store / App Store).

```bash
cd mobile
npm install
npx expo start
```

1. Terminalde çıkan QR kodu telefonunuzla okutun. Android'de Expo Go içinden, iPhone'da kamera uygulamasıyla.
2. Telefon ile bilgisayar **aynı Wi-Fi ağında** olmalı.
3. Uygulamanın ana ekranındaki **Sunucu adresi** alanına `http://<bilgisayar-IP>:8000` yazıp **Bağlantıyı Test Et**'e basın.
   Bu adresi kalıcı yapmak için `mobile/.env` dosyası oluşturup içine `EXPO_PUBLIC_API_URL=http://192.168.1.35:8000` yazabilirsiniz (`.env.example` dosyasına bakın).
4. **Görsel Seç** → **Galeriden Seç** ya da **Kamerayla Çek** → **Bu Görselle Analiz Et**.

Telefon yoksa aynı uygulama tarayıcıda da açılabilir: `npx expo start --web` (sunucu adresi olarak `http://localhost:8000` girin).

> Expo Go'nun SDK sürümü projeyle (Expo SDK 58) uyumlu olmalı. Telefondaki Expo Go güncel değilse mağazadan güncelleyin.

### 3. Sunucusuz kullanım: model telefonun içinde (iPhone ve Android)

Aynı uygulamanın web/PWA derlemesinde model, telefonun tarayıcısında **ONNX Runtime Web
(WebAssembly)** ile çalışır. Bilgisayar ve sunucu gerekmez; görsel telefondan çıkmaz.

```bash
cd mobile
npm install
npm run build:web          # çıktı: mobile/dist-web (yaklaşık 32 MB, model dahil)
```

`dist-web` klasörü herhangi bir statik barındırma servisine yüklenebilir (sayfa göreli yollarla
çalışır, alt klasörden de açılır). Telefonda adresi açın → ana ekranda **"Bu cihazda"** seçili olsun
→ **Görsel Seç** → Galeri ya da Kamera → **Analiz Et**. İlk analizde model (yaklaşık 17 MB) bir kez indirilir.

iPhone'da uygulama gibi kullanmak için: Safari → **Paylaş** → **Ana Ekrana Ekle**.

Bilgisayarda denemek için: `npx serve dist-web` (veya `python -m http.server -d dist-web`), sonra
tarayıcıda `http://localhost:3000` (veya `:8000`).

## Modeli baştan eğitmek (isteğe bağlı)

1. Veri setini indirin: https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection → **Download**.
   İnen `archive.zip` dosyasını `dataset/raw/` içine çıkarın. Sonuçta `dataset/raw/images/` ve `dataset/raw/annotations/` klasörleri oluşmalı.
2. Proje kökünden şu komutları çalıştırın:

```bash
pip install -r backend/requirements-dev.txt   # eğitim + analiz scriptleri (onnx, matplotlib…)
python dataset/scripts/inspect_dataset.py --raw dataset/raw --out results/dataset_report.json
python dataset/scripts/convert_voc_to_yolo.py --raw dataset/raw --out dataset/yolo
python -m pytest dataset/tests -v
python model/train.py --epochs 12 --imgsz 416 --batch 16 --device cpu   # GPU varsa: --device 0
python model/evaluate.py --weights model/weights/best.pt
python model/predict.py --source dataset/yolo/images/test --limit 10

# temel yöntem (ön-eğitimsiz, sıfırdan) ve karşılaştırma
python model/train.py --weights yolov8n.yaml --epochs 12 --name baseline_scratch_yolov8n --save-as baseline_scratch.pt
python model/compare_baseline.py

# model v2: ek veri (Kaggle muhammetzahitaydn/hardhat-vest-dataset-v3, CC0) ile ince ayar
#   veri setinin ZIP'ini indirin, sonra:
python dataset/scripts/build_v2_dataset.py --zip hardhat-vest-dataset-v3.zip   # sızıntısız alt küme → dataset/yolo_v2
cp model/weights/best.pt model/weights/best_v1.pt
python model/train.py --data dataset/yolo_v2/data.yaml --weights model/weights/best_v1.pt \
    --epochs 6 --warmup-epochs 1 --name baret_yolov8n_v2 --save-as best_v2.pt
cp model/weights/best_v2.pt model/weights/best.pt
python model/compare_v1_v2.py                # v1 ve v2, iki test kümesinde

# analizler ve dışa aktarma
python dataset/scripts/quality_analysis.py   # görüntü kalitesi (parlaklık, kontrast, bulanıklık)
python model/condition_analysis.py           # hataların koşullara göre dağılımı
python model/explain_gradcam.py              # Grad-CAM açıklanabilirlik
python model/export.py                       # ONNX'e aktarma + PyTorch ile birebir doğrulama
python model/threshold_analysis.py           # "Kontrol edin" eşiğinin doğrulama kümesinde seçimi
```

GPU'nuz yoksa `model/train_colab.ipynb` defterini Google Colab'da açıp ücretsiz T4 GPU ile daha
uzun (60 epoch, 640 piksel) eğitim yapabilirsiniz. 640 piksel ile eğitirseniz backend'i
`IMG_SIZE=640` ortam değişkeniyle başlatın.

## Testler

```bash
cd backend && python -m pytest -v            # API, model yükleme, hatalı dosya testleri
cd .. && python -m pytest dataset/tests -v   # dönüşüm ve sızıntı testleri (veri gerekli)
python tests/e2e_test.py                     # uçtan uca: canlı sunucu + mobil API istemcisi
# arayüz ekran görüntüleri + bellek/süre ölçümü (Playwright ve Chrome gerekli)
cd mobile && EXPO_PUBLIC_API_URL=http://127.0.0.1:8000 npx expo export --platform web --output-dir ../webdist && cd ..
python tests/ui_screenshots.py --web webdist
# sunucusuz (cihaz üzerinde) sürümün testi: backend kapalıyken 11 görsel, Python sonuçlarıyla karşılaştırma
cd mobile && npm run build:web && cd ..
python tests/ondevice_test.py
# sunucu modu: backend uygulamayı sunar, ağ IP'siyle bağlanılır (telefon senaryosu)
cd mobile && npm run build:web:backend && cd ..
python tests/server_mode_web_test.py
```

## Backend ayarları (ortam değişkenleri)

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `MODEL_PATH` | `model/weights/best.pt` | Model dosyası |
| `CONF_THRESHOLD` | `0.35` | Güven eşiği |
| `IOU_THRESHOLD` | `0.5` | NMS IoU eşiği |
| `HELMET_CONFIRM_THRESHOLD` | `0.55` | Bunun altındaki baretli tespitler "Kontrol edin" (doğrulama kümesinde seçildi) |
| `IMG_SIZE` | `416` | Tahmin görüntü boyutu |
| `MAX_FILE_MB` | `10` | En büyük yükleme boyutu |
| `WEB_APP_DIR` | `backend/web_app` | Sunucunun `/app` adresinde sunduğu uygulama (yeniden üretmek: `cd mobile && npm run build:web:backend`) |

## Sınırlılıklar (özet)

Model 416×416 piksellik, çoğunlukla yakın/orta mesafeden çekilmiş web görselleriyle eğitildi.
Çok uzak, çok küçük, arkadan görünen veya kısmen kapanmış başlarda; gece, sis gibi koşullarda ve
şapka/kask/kapüşon gibi baret benzeri nesnelerde hata yapabilir. Telefonla farklı açılardan çekilmiş
fotoğraflarda başarının test setindeki kadar yüksek olacağı varsayılmamalıdır. Ayrıntılar proje raporunun 3.4 ve 3.5 bölümlerinde.
