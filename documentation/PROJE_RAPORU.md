# BaretAsist – Proje Raporu

**Safety Helmet Detection – İş Güvenliği Baret Tespiti**
YOLOv8n tabanlı nesne tespiti · FastAPI backend · React Native (Expo) mobil uygulama

Bu rapor, değerlendirme formundaki dört soru ve yirmi ölçüte göre bölümlenmiştir. Her başlığın
yanındaki etiket, karşıladığı ölçütü gösterir (ör. **[S1.2]** = Soru 1, 2. ölçüt). Rapordaki tüm
sayılar bu projede yapılan gerçek çalıştırmalardan alınmıştır. Ham çıktılar `results/` klasöründedir.

| Soru | Ölçüt | Bölüm |
|---|---|---|
| 1 | Problem tanımı ve başarı ölçütü | 1.1 |
| 1 | Veri setinin kaynağı ve tanıtılması | 1.2 |
| 1 | Görüntü elde etme koşulları ve veri kalitesi | 1.3 |
| 1 | Görüntü ön işleme | 1.4 |
| 1 | Veri bölme ve veri artırma | 1.5 |
| 2 | Yöntem seçimi ve temel model | 2.1 |
| 2 | Model mimarisi | 2.2 |
| 2 | Eğitim süreci | 2.3 |
| 2 | Aşırı öğrenme ile mücadele | 2.4 |
| 2 | Model kaydı ve mobil entegrasyon hazırlığı | 2.5 |
| 3 | Performans sonuçlarının sunumu | 3.1 |
| 3 | Grafikler ve görselleştirme | 3.2 |
| 3 | Görsel sonuçlar | 3.3 |
| 3 | Hata analizi | 3.4 |
| 3 | Açıklanabilirlik ve sınırlılıklar | 3.5, 3.6 |
| 4 | Mobil uygulama tasarımı (UI) | 4.1 |
| 4 | Kullanılabilirlik ve kullanıcı deneyimi (UX) | 4.2 |
| 4 | Modelin mobil tarafa entegrasyonu | 4.3 |
| 4 | Teknik çalışırlık ve performans | 4.4 |
| 4 | Sonuç, kaynakça ve akademik bütünlük | 4.5, Kaynakça |

---

## SORU 1 – Problem Tanımı, Görüntü Veri Seti ve Ön İşleme

### 1.1 Problem tanımı ve başarı ölçütü [S1.1]

**Problem.** İnşaat sektörü iş kazası kaynaklı ölümlerde ilk sıradadır. 2022 SGK verilerine göre
Türkiye'deki 1.517 ölümlü iş kazasının 422'si (%27,8) inşaat sektöründe yaşanmıştır [1]. Dünya
genelinde iş kazaları yılda yaklaşık 330 bin ölüme yol açmaktadır [2]. Baret, düşen cisimlere ve
darbelere karşı temel kişisel koruyucu donanımdır. Sahada baret kullanımının denetimi ise çoğunlukla
insan gözüyle ve aralıklı olarak yapılır.

**Görev türü: nesne tespiti (object detection).** Bir sahne fotoğrafında birden fazla çalışan
bulunur ve her birinin durumu ayrı ayrı bilinmelidir:
- *Görüntü sınıflandırma* görsele tek bir etiket verir. Kaç kişinin baretsiz olduğunu ve nerede
  olduklarını söyleyemez.
- *Segmentasyon* piksel maskesi gerektirir. Veri setinde maske yoktur ve sayım için gerekmez.
- *Nesne tespiti* her başın konumunu (sınırlayıcı kutu) ve sınıfını birlikte verir. Kişi sayısı,
  baretsiz sayısı ve uyum oranı doğrudan bu çıktıdan hesaplanır. Veri setinin etiketleri de kutudur.

Sınıflar: `helmet` (baret takan kişinin başı) ve `head` (baret takmayan kişinin başı).

**Başarı ölçütleri ve gerekçeleri:**

| Ölçüt | Neden seçildi |
|---|---|
| **mAP50** (ana ölçüt) | Nesne tespitinde standart ölçüttür (PASCAL VOC [3]). Hem konumu (IoU ≥ 0,5) hem sınıfı birlikte değerlendirir ve eşikten bağımsızdır. Literatürle karşılaştırılabilir. |
| **mAP50-95** | Kutuların ne kadar sıkı oturduğunu ölçer (COCO ölçütü [4]). |
| **`head` sınıfı recall** | İş güvenliğinde en pahalı hata kaçırılan baretsiz kişidir. Bu yüzden baretsiz sınıfında duyarlılık ayrıca izlenir. |
| **Baretsiz → baretli karışma oranı** | Baretsiz bir kişinin "baretli" sanılması, sistemin yanlış güven vermesi demektir. En tehlikeli hata türüdür. |
| **Görsel düzeyinde ihlal recall'ı** | Uygulamanın kullanıcıya verdiği asıl karar "bu fotoğrafta ihlal var mı?" sorusudur. |

Accuracy kullanılmadı: nesne tespitinde "doğru negatif" (boş arka plan) sayılamaz. Bu yüzden
accuracy tanımsızdır ya da anlamsız biçimde yüksek çıkar.

### 1.2 Veri setinin kaynağı ve tanıtılması [S1.2]

| Özellik | Değer |
|---|---|
| Ad | Safety Helmet Detection (özgün adı: Hard Hat Workers) |
| Kaynak | Kaggle `andrewmvd/hard-hat-detection` [5]; özgün kaynak MakeML [6] |
| Lisans | **CC0: Public Domain** (Kaggle sayfasında belirtilmiş) |
| Görsel sayısı | 5.000 |
| Çözünürlük | 416×416 (birkaçı 415×416 / 416×415 / 415×415) |
| Kanal / biçim | 3 kanal RGB, kanal başına 8 bit, PNG |
| Etiket türü | Sınırlayıcı kutu (bounding box), Pascal VOC XML; görsel başına bir XML |
| Sınıflar | helmet 18.966 · head 5.785 · person 751 nesne |
| Görsel başına nesne | ortanca 4, ortalama 5,1, en çok 68 |

**`person` sınıfı neden çıkarıldı?** Bu sınıf 5.000 görselin yalnızca 158'inde (%3) etiketlenmiştir.
Diğer görsellerde de insan gövdeleri vardır ama etiketlenmemiştir. Bu sınıfla eğitilen model,
etiketsiz binlerce gövdeyi "arka plan" olarak öğrenmeye zorlanırdı. Görev zaten baş düzeyinde
çözülür: her kişi bir `helmet` ya da `head` kutusuyla temsil edilir.

**Sınıf dengesizliği:** Baretli başlar baretsizlerden 3,3 kat fazladır. Bkz. 3.1: `head` sınıfının
test mAP50 değeri (v1: 0,910, v2: 0,899) `helmet` sınıfına (v1: 0,933, v2: 0,922) yakın çıktığı için
ek dengeleme yapılmadı.

**Etik uygunluk:**
- Veri seti CC0 lisanslıdır: akademik ve ticari kullanım, değiştirme ve paylaşım serbesttir.
- Görüntülerde gerçek kişilerin yüzleri vardır. Görüntüler kamuya açık web kaynaklarından
  derlenmiştir ve kimlik bilgisi (ad, kimlik no vb.) içermez. EXIF'te kamera veya konum bilgisi yoktur.
- Projede yeni kişisel veri toplanmamıştır. Backend analiz için gelen görselleri **diske kaydetmez**:
  görsel bellekte işlenir ve yanıt döndükten sonra silinir.
- Gerçek bir işyerinde kullanılırsa çalışanların bilgilendirilmesi ve 6698 sayılı KVKK kapsamında
  açık rıza/aydınlatma yükümlülükleri gerekir. Sistem disiplin aracı olarak değil, önleyici
  bir uyarı aracı olarak konumlandırılmalıdır.

**Ek veri seti (model v2).** Uygulamanın gerçek iPhone denemesinde, model yakın plan ve şantiye
dışı fotoğraflarda yanıldı (3.6). Bu nedenle ikinci bir açık veri setinden ek görseller alındı:

| Özellik | Değer |
|---|---|
| Ad / kaynak | HardHat-Vest Dataset v3, Kaggle `muhammetzahitaydn/hardhat-vest-dataset-v3` [20] |
| Lisans | **CC0: Public Domain** |
| İçerik | 23.673 görsel (640×640, YOLO biçimi); sınıflar: baret, yelek, baş |
| Alt kaynaklar (dosya adından) | SHWD / Xie "Hardhat" [21], SCUT-HEAD sınıf ve web görselleri [22], Hard Hat Workers |
| Kutu tanımı | "Baret" kutusu bareti ve yüzü birlikte kapsar: bizim `helmet` tanımıyla aynı (örnek çizimlerle kontrol edildi) |

**Kararlar** (`dataset/scripts/build_v2_dataset.py`):
- Hard Hat Workers kaynaklı 3.191 görselin **tamamı çıkarıldı**: bu görseller bizim veri setimizle
  aynı kaynaktan geliyor ve test kümemize sızabilirdi.
- Kalan adaylardan, bizim doğrulama/test görsellerimizle yakın kopya olan 23 görsel dHash ile çıkarıldı.
- Sınıf eşlemesi: baret → `helmet`, baş → `head`; yelek etiketleri atıldı (133 görselde yalnızca yelek vardı, çıkarıldı).
- Seçilen alt küme: SCUT-HEAD web görsellerinin (yakın/orta plan baretsiz kişiler) tamamı, SCUT-HEAD
  sınıf görsellerinden 600, şantiye kaynaklarından 2.400 görsel; toplam **5.155 görsel**.
- Etik: SCUT-HEAD görselleri kamuya açık sınıf ve web fotoğraflarıdır; kimlik bilgisi içermez.

### 1.3 Görüntü elde etme koşulları ve veri kalitesi [S1.3]

**Elde etme koşulları.** Görüntüler tek bir kameradan değil, internetteki şantiye ve fabrika
fotoğraflarından derlenmiştir. 5.000 görselin hiçbirinde kamera marka/model EXIF bilgisi yoktur.
Bu yüzden sensör, lens ve pozlama ayarları bilinmemektedir. Görüntüler kaynakta 416 piksele
küçültülmüş ve PNG olarak kaydedilmiştir. Sahneler gündüz dış mekân ağırlıklıdır; az sayıda gece,
iç mekân ve kapalı alan görüntüsü vardır. Çekim açısı çoğunlukla göz hizası veya hafif yukarıdan,
mesafe yakın ile orta arasındadır.

**Nicel kalite analizi** (`dataset/scripts/quality_analysis.py`, 5.000 görselin tamamı):

| Ölçüm | Yöntem | Ortanca | Sorunlu görsel |
|---|---|---|---|
| Parlaklık | Gri ton ortalaması (0–255) | 128 | %3,4 karanlık (<60), %3,3 aşırı parlak (>190) |
| Kontrast | Gri ton standart sapması | 61,9 | %1,9 düşük kontrast (<35) |
| Keskinlik / bulanıklık | Laplace varyansı [7] | 866 | %0,3 bulanık (<100) |
| Pozlama | ≤5 veya ≥250 olan piksel oranı | %1 | %17,7'sinde piksellerin %10'dan fazlası kırpılmış (çoğunlukla beyaz gökyüzü, karşı ışık) |
| Gürültü | Görsel − 3×3 medyan filtre farkının std'si | 6,8 | düşük; filtreleme gerektirmiyor |

![Veri kalitesi dağılımları](../results/data_quality.png)

**Nitel olarak gözlenen kalite sorunları:**
- **Filigran (watermark):** Birçok görselde haber sitesi logoları vardır.
- **Ayna yansıması dolgusu:** Bazı görsellerin kenarları ayna yansımasıyla doldurulmuştur.
  Yansımadaki başlar bazen etiketlenmiş, bazen etiketlenmemiştir.
- **Eksik etiketler:** Bazı küçük ve uzak başlar etiketlenmemiştir.
- **Küçük nesneler:** Baretli kutuların 4.232'si (%22), baretsiz kutuların 1.577'si (%27)
  20 pikselden küçüktür. Kutu boyutunun ortancası baretli için 31, baretsiz için 26 pikseldir.

### 1.4 Görüntü ön işleme [S1.4]

| Adım | Uygulama | Gerekçe |
|---|---|---|
| Okuma ve renk uzayı | OpenCV ile BGR okunur, modele **RGB**'ye çevrilerek verilir | COCO ön-eğitimi RGB ile yapılmıştır. Baretin rengi (sarı, beyaz, kırmızı) ayırt edici bir ipucudur; gri tona çevrilmedi. |
| Yeniden boyutlandırma | **Letterbox**: en-boy oranı korunarak 416 piksele sığdırılır, kenarlar (114,114,114) griyle doldurulur | Görseller zaten 416 piksel. Daha büyük boyut yeni bilgi eklemez, CPU süresini 2,4 kat artırır. En-boy oranının korunması baş şeklinin bozulmasını önler. |
| Normalizasyon | Piksel / 255 → [0,1], float32, NCHW | YOLOv8 eğitim ve çıkarımında kullanılan standart giriş ölçeği. |
| Histogram işlemleri | **Uygulanmadı** | Histogram eşitleme renk dağılımını değiştirerek baret rengi ipucunu bozar. Bunun yerine eğitimde HSV renk/parlaklık artırımı ile ışık değişimine dayanıklılık kazandırıldı (1.5). Aynı işlem mobil/sunucu tarafında da tekrarlanmak zorunda kalırdı. |
| Filtreleme (gürültü giderme, keskinleştirme) | **Uygulanmadı** | Ölçülen gürültü düşük, bulanık görsel oranı %0,3. Filtreleme küçük başların ayrıntısını yok edebilir. |
| Etiket dönüşümü | VOC (xmin, ymin, xmax, ymax, piksel) → YOLO (sınıf, x_merkez, y_merkez, g, y; 0–1) | Ayrıntı aşağıda. |

**VOC → YOLO dönüşümü** (`dataset/scripts/convert_voc_to_yolo.py`):

```
x_merkez = (xmin + xmax) / 2 / G      genişlik  = (xmax − xmin) / G
y_merkez = (ymin + ymax) / 2 / Y      yükseklik = (ymax − ymin) / Y
```

Örnek (`hard_hat_workers0`, 416×416): `<xmin>357 <ymin>116 <xmax>404 <ymax>175` →
`0 0.914663 0.349760 0.112981 0.141827`.

Dönüşümde görüntü boyutu XML'den değil görselin kendisinden okunur. Sınır dışına taşan kutular
kırpılır, 2 pikselden küçük kutular atılır (yalnızca 1 kutu atıldı). Doğruluk otomatik testle
kontrol edilir: 200 rastgele görselde YOLO etiketinden geri hesaplanan kutular XML ile ±1 piksel
içinde birebir aynıdır ve sınıflar karışmamıştır.

Aynı ön işleme eğitimde, değerlendirmede, backend'de ve ONNX doğrulamasında kullanılır (bkz. 2.5).

### 1.5 Veri bölme ve veri artırma [S1.5]

**Bölme: %70 / %15 / %15, sabit tohum 42.**

| Bölüm | Görsel | helmet | head |
|---|---|---|---|
| Eğitim | 3.500 | 13.198 | 4.205 |
| Doğrulama | 750 | 2.878 | 675 |
| Test | 750 | 2.889 | 905 |

**Sızıntının önlenmesi.** Aynı sahnenin neredeyse aynı iki karesi biri eğitime, biri teste düşerse
test başarısı yapay olarak yükselir. Bunu önlemek için:
1. Her görselin 64 bitlik **fark hash'i (dHash)** [8] hesaplandı: görsel 9×8 gri tona
   küçültülür ve yan yana piksellerin karşılaştırmasıyla 64 bitlik bir parmak izi oluşturulur.
2. Hamming mesafesi ≤ 6 olan görseller **union-find** ile aynı gruba kondu. Sonuçta 98 grup
   (204 görsel) bulundu; en büyük grupta 4 görsel var.
3. Bölme **görsel düzeyinde değil grup düzeyinde** yapıldı. Hiçbir grup birden fazla bölüme yayılmadı.
4. Otomatik test, hiçbir test görselinin eğitim kümesinde yakın kopyası olmadığını bağımsız olarak doğrular.
5. Test kümesi yalnızca en sonda, bir kez değerlendirildi. Model seçimi doğrulama kümesine göre yapıldı.

**Model v2 bölmesi.** Ek veri, yakın kopyalar gruplanarak %70 / %10 / %20 bölündü ve v1 verisine eklendi.
v1'in test kümesi değiştirilmeden ayrı tutuldu:

| Bölüm | Görsel | helmet | head | İçerik |
|---|---|---|---|---|
| Eğitim | 7.108 | 18.406 | 46.882 | v1 eğitim (3.500) + ek veri (3.608) |
| Doğrulama | 1.266 | 3.503 | 5.437 | v1 doğrulama (750) + ek veri (516) |
| test_v1 | 750 | 2.889 | 905 | v1 test kümesi (değişmedi) |
| test_yeni | 1.031 | 1.377 | 16.315 | Ek veriden ayrılan test kümesi |

Ek verideki 58 yakın kopya grubunun hiçbiri birden fazla bölüme yayılmadı.

**Veri artırma yalnızca eğitim verisine uygulandı.** Ultralytics artırmaları eğitim veri yükleyicisinde
her adımda rastgele ve bellekte uygular; diske yeni görsel yazılmaz. Doğrulama ve test görsellerine
yalnızca letterbox ve normalizasyon uygulanır.

| Artırma | Değer | Gerekçe |
|---|---|---|
| Mosaic | 1,0 (son 4 epoch kapalı) | Dört görseli birleştirerek küçük nesne ve kalabalık sahne çeşitliliğini artırır |
| HSV ton / doygunluk / parlaklık | 0,015 / 0,7 / 0,4 | Işık ve renk değişimine dayanıklılık (histogram eşitleme yerine). Ton değişimi küçük tutuldu ki baret rengi bozulmasın. |
| Ölçek | ±%50 | Farklı çekim mesafeleri |
| Öteleme | ±%10 | Kadraj kayması |
| Yatay çevirme | %50 | Gerçekçi: sağ/sol simetri |
| Dikey çevirme | **0** | Baş aşağı insan gerçekçi değil |

---

## SORU 2 – Yöntem Geliştirme, Eğitim ve Model Kaydı

### 2.1 Yöntem seçimi ve temel model [S2.1]

**Neden derin öğrenme, neden klasik yöntem değil?** Klasik yaklaşımlar (ör. HOG + SVM ile baş
tespiti ve renk eşikleme ile baret kontrolü) sabit renk ve ışık varsayar. Bu veri setinde baretler
sarı, beyaz, kırmızı, mavi ve turuncudur; ışık koşulları ve ölçek çok değişkendir. Ayrıca baretsiz
başta saç, şapka ve kapüşon gibi çok farklı görünümler vardır. Evrişimsel ağlar bu öznitelikleri
veriden öğrenir.

**Neden YOLOv8n?**
- **Tek aşamalı (one-stage) dedektör** [9]: görüntüyü bir kez işler, iki aşamalı yöntemlerden
  (Faster R-CNN) çok daha hızlıdır.
- **Nano boyut:** 3,14 milyon parametre, 8,8 GFLOPs, 6,5 MB. GPU olmadan CPU'da görsel başına
  yaklaşık 35–45 ms'de çalışır.
- **Anchor-free** ve **ayrık (decoupled) başlık**: küçük nesnelerde eski YOLO sürümlerine göre daha iyidir.
- COCO [4] üzerinde ön-eğitimli ağırlık ile **transfer öğrenme** yapılabilir.

**Temel yöntem (baseline): aynı YOLOv8n mimarisi, ön-eğitim olmadan (rastgele ağırlıklarla) sıfırdan eğitim.**
Veri, artırmalar, epoch sayısı, görüntü boyutu ve batch boyutu birebir aynı tutuldu. Böylece
karşılaştırmadaki tek fark transfer öğrenmedir. Sonuçlar 3.1'dedir.

### 2.2 Model mimarisi [S2.2]

```
Giriş 3×416×416 (RGB, 0–1)
 │
 ├─ OMURGA (Backbone, CSPDarknet) ─ Conv (adım 2) + C2f blokları + SPPF
 │    Katman 0–9: kenar → doku → parça → nesne özellikleri; çözünürlük 416 → 13
 │
 ├─ BOYUN (Neck, PAN-FPN [10][11]) ─ Upsample + Concat + C2f
 │    Derin (anlamsal) ve sığ (ayrıntılı) özellikleri birleştirir
 │    Çıkışlar: P3 52×52 (adım 8, küçük başlar) · P4 26×26 (adım 16) · P5 13×13 (adım 32)
 │
 └─ BAŞLIK (Detect, anchor-free, ayrık)
      Her ızgara hücresi için: kutu dağılımı (DFL, 4×16) + 2 sınıf olasılığı (sigmoid)
      Toplam aday: 52² + 26² + 13² = 3.549
```

| Bileşen | Ayrıntı |
|---|---|
| Temel blok | Conv = Conv2d + BatchNorm + **SiLU** aktivasyon |
| C2f | Kısmi bağlantılı darboğaz blokları (gradyan akışı ve parametre verimliliği) |
| SPPF | 5×5 max-pool'ların art arda uygulanmasıyla çok ölçekli bağlam |
| Çıktı | Ham tensör [1, 6, 3549]: her aday için (cx, cy, g, y, p_helmet, p_head) |
| Kayıp | Kutu: **CIoU** [12] (ağırlık 7,5) + **DFL** [13] (1,5); sınıf: **ikili çapraz entropi** (0,5) |
| Son işleme | Güven ≥ 0,35 → sınıf bazında **NMS** (IoU 0,5) |

Klasik öznitelikler (kenar, HOG, SIFT) elle tasarlanmaz. İlk katmanlar kenar ve renk geçişlerini,
derin katmanlar baret kubbesi, siperlik ve saç/yüz dokusu gibi parçaları kendisi öğrenir
(bkz. 3.5, Grad-CAM).

### 2.3 Eğitim süreci [S2.3]

| Başlık | Değer |
|---|---|
| Donanım | Intel Xeon @ 2,30 GHz, **2 vCPU, GPU yok**, Linux |
| Yazılım | Python 3.13 · PyTorch 2.15 (CPU) · Ultralytics 8.4.236 · OpenCV 5.1 · NumPy 2.5 · ONNX Runtime 1.23 |
| Başlangıç ağırlığı | `yolov8n.pt` (COCO ön-eğitimli) |
| Optimizer | **AdamW** [14] (Ultralytics otomatik seçimi), lr = 0,001667, momentum 0,9 |
| Öğrenme oranı planı | 3 epoch ısınma (warm-up), ardından doğrusal azalma (lrf = 0,01) |
| Ağırlık azaltma | 0,0005 |
| Epoch / batch / görüntü | 12 / 16 / 416 |
| Erken durdurma | patience = 15 (12 epoch'ta tetiklenmedi) |
| En iyi ağırlık seçimi | Doğrulama "fitness" değeri = 0,1·mAP50 + 0,9·mAP50-95 |
| Tekrarlanabilirlik | seed = 42, deterministic = True |
| Eğitim süresi | **1 saat 56 dakika** (epoch başına yaklaşık 9,7 dk) |
| Temel model eğitimi | Aynı ayarlar, `yolov8n.yaml` (rastgele ağırlık), 1 sa 54 dk |

**Model v2 ince ayarı:**

| Başlık | Değer |
|---|---|
| Başlangıç ağırlığı | v1 (`best_v1.pt`) |
| Veri | 7.108 eğitim / 1.266 doğrulama görseli (1.5) |
| Epoch / ısınma / batch / görüntü | 6 / 1 epoch / 16 / 416 |
| Diğer ayarlar | v1 ile aynı (AdamW otomatik, artırmalar, seed 42); son 2 epoch mosaic kapalı |
| Eğitim süresi | **1 saat 58 dakika** (epoch başına yaklaşık 20 dk) |

GPU olmadığı için epoch sayıları 12 (v1) ve 6 (v2) ile sınırlandı. Google Colab'da GPU ile daha uzun eğitim için
`model/train_colab.ipynb` defteri hazırdır.

### 2.4 Aşırı öğrenme ile mücadele [S2.4]

| Teknik | Uygulama |
|---|---|
| Transfer öğrenme | COCO ağırlıkları, 3.500 görsellik küçük veride ezberlemeyi azaltır (etkisi 3.1'de ölçüldü) |
| Veri artırma | Mosaic, HSV, ölçek, öteleme, yatay çevirme (1.5) |
| Ağırlık azaltma (L2) | 0,0005 |
| Batch normalization | Her Conv bloğunda; YOLO mimarisinde Dropout yerine düzenleyici görevi görür |
| Erken durdurma + en iyi ağırlık | patience = 15; doğrulama başarısı en yüksek epoch kaydedilir |
| Sızıntısız bölme | Doğrulama başarısının gerçekçi olmasını sağlar (1.5) |

![Eğitim ve doğrulama eğrileri](../results/egitim_egrileri.png)

| Epoch | train box | train cls | val box | val cls | val mAP50 | val mAP50-95 |
|---|---|---|---|---|---|---|
| 1 | 1,591 | 1,462 | 1,430 | 0,947 | 0,823 | 0,485 |
| 3 | 1,483 | 0,984 | 1,445 | 1,029 | 0,791 | 0,448 |
| 6 | 1,417 | 0,853 | 1,317 | 0,752 | 0,894 | 0,547 |
| 9 | 1,305 | 0,696 | 1,277 | 0,654 | 0,912 | 0,572 |
| 12 | 1,225 | 0,608 | 1,228 | 0,593 | 0,927 | 0,597 |

**Yorum:**
- Eğitim ve doğrulama kayıpları birlikte düşüyor. Doğrulama kaybının yükselmeye başladığı bir
  nokta yok, yani aşırı öğrenme belirtisi yok.
- 3. epoch'taki geçici düşüş, ısınma bitip öğrenme oranının en yüksek seviyeye çıkmasından kaynaklanır.
- Son 4 epoch'ta mosaic kapatıldı (close_mosaic). Eğitim görüntüleri test görüntülerine benzediği
  için kayıplarda belirgin bir düşüş görülür.
- Doğrulama mAP'si son epoch'ta hâlâ yükseliyor. Bu, modelin **az öğrenme** tarafında olduğunu
  gösterir: daha uzun eğitim yarar sağlar.
- Test ve doğrulama sonuçlarının çok yakın olması (mAP50 0,921 ve 0,927) genellemenin iyi olduğunu doğrular.

**Model v2 ince ayar eğrileri** (birleşik doğrulama kümesi, ek verideki çok sayıda küçük baş nedeniyle
mutlak değerler v1 doğrulamasıyla doğrudan karşılaştırılamaz):

![v2 eğitim ve doğrulama eğrileri](../results/egitim_egrileri_v2.png)

| Epoch | train box | train cls | val box | val cls | val mAP50 | val mAP50-95 |
|---|---|---|---|---|---|---|
| 1 | 1,651 | 0,942 | 1,531 | 0,843 | 0,817 | 0,439 |
| 2 | 1,621 | 0,916 | 1,486 | 0,821 | 0,842 | 0,465 |
| 3 | 1,580 | 0,876 | 1,447 | 0,741 | 0,850 | 0,476 |
| 4 | 1,554 | 0,838 | 1,434 | 0,761 | 0,863 | 0,487 |
| 5 | 1,501 | 0,746 | 1,420 | 0,681 | 0,880 | 0,504 |
| 6 | 1,460 | 0,701 | 1,387 | 0,641 | 0,888 | 0,513 |

v2'de de eğitim ve doğrulama kayıpları birlikte düşüyor; aşırı öğrenme belirtisi yok ve doğrulama
mAP'si son epoch'ta hâlâ yükseliyor.

### 2.5 Model kaydı ve mobil entegrasyon hazırlığı [S2.5]

| Dosya | Biçim | Boyut | Kullanım |
|---|---|---|---|
| `model/weights/best.pt` | PyTorch (Ultralytics), **model v2** | 6,5 MB | FastAPI backend |
| `model/weights/best_v1.pt`, `baseline_scratch.pt` | PyTorch | 6,5 / 6,2 MB | Karşılaştırma (v1, temel model) |
| `model/weights/best.onnx` | **ONNX** (opset 17, sabit boyut) | 12,7 MB | Telefonda çıkarım (ONNX Runtime Web, uygulamanın "Bu cihazda" modu); ayrıca ONNX Runtime ile Android, iOS, C++, Java |

**Giriş/çıkış tanımı** (`results/export_report.json`):

| Parametre | Değer |
|---|---|
| Giriş tensörü | `images` · [1, 3, 416, 416] · float32 · NCHW |
| Renk sırası / aralık | RGB · piksel / 255 → [0, 1] |
| Boyutlandırma | Letterbox: en-boy oranı korunur, ortalanır, dolgu rengi (114, 114, 114) |
| Çıkış tensörü | `output0` · [1, 6, 3549] · (cx, cy, g, y, p_helmet, p_head), 416 piksel koordinatında |
| Son işleme | skor = max(p_helmet, p_head) ≥ 0,35 → sınıf bazında NMS (IoU 0,5) → letterbox'tan orijinal koordinata dönüş |
| Sınıf adları | 0: helmet, 1: head |

**Doğrulama** (`model/export.py`): ONNX modeli, Ultralytics kullanılmadan yalnızca onnxruntime,
OpenCV ve elle yazılmış ön/son işlemeyle 750 test görselinde çalıştırıldı ve PyTorch modeliyle karşılaştırıldı:

| Kontrol | Sonuç |
|---|---|
| Sayıları birebir aynı görsel | 750 / 750 |
| Kutu sayısı (PyTorch / ONNX) | 3.518 / 3.518, hepsi IoU > 0,9 ile eşleşti |
| En büyük koordinat farkı | 0,0003 piksel |
| En büyük güven farkı | 0,000002 |
| CPU süresi (ön + son işleme dahil) | ONNX 42 ms · PyTorch 55 ms (bu ölçümde makine daha yüklüydü; v1'de 31 / 41 ms) |

Böylece ön işleme parametrelerinin doğruluğu kanıtlanmış olur: aynı adımlar başka bir dilde
uygulandığında aynı sonuç alınır. Nitekim mobil uygulamanın cihaz modu bu adımları TypeScript'te
uygular ve 11 görselde PyTorch ile aynı sayıları üretir (4.3, 4.4). TFLite'a dönüşüm de mümkündür
(Ultralytics `format=tflite`, TensorFlow kurulu bir ortamda), ancak bu projede gerçekleştirilmedi.

---

## SORU 3 – Sonuçlar, Görselleştirme ve Hata Analizi

### 3.1 Performans sonuçlarının sunumu [S3.1]

**Model sürümleri.** Projede iki model sürümü vardır; uygulamada kullanılan **v2**'dir:

| Sürüm | Eğitim | Ağırlık dosyası |
|---|---|---|
| v1 | COCO ağırlıklarından, yalnızca Hard Hat Workers ile 12 epoch | `model/weights/best_v1.pt` |
| **v2 (son model)** | v1'den başlayarak, Hard Hat Workers + ek veri (bkz. 1.2) ile 6 epoch ince ayar | `model/weights/best.pt` (= `best_v2.pt`) |

v2'ye geçiş nedeni: uygulama gerçek bir iPhone'da denendiğinde, yakın plan bir selfie'de baret
takmayan bir kişi "baretli" sınıflandırıldı (3.6). Hata analizi, v1'in şantiye dışı, yakın plan
baretsiz kişilerde zayıf olduğunu gösterdi.

**İki test kümesi.** Test kümeleri yalnızca en sonda, bir kez değerlendirildi:
- **test_v1:** Hard Hat Workers test kümesi (750 görsel, 3.794 nesne), şantiye fotoğrafları.
- **test_yeni:** Ek veriden ayrılmış 1.031 görsel (17.692 nesne): yakın plan ve sınıf ortamında baretsiz
  kişiler (SCUT-HEAD) ile farklı şantiye fotoğrafları.

**a) Temel yöntem karşılaştırması: transfer öğrenmenin etkisi** (test_v1; aynı veri, aynı 12 epoch):

| Model | Ön-eğitim | Precision | Recall | mAP50 | mAP50-95 | Eğitim süresi |
|---|---|---|---|---|---|---|
| Temel: YOLOv8n sıfırdan | Yok | 0,854 | 0,691 | 0,788 | 0,455 | 1 sa 54 dk |
| YOLOv8n transfer (v1) | COCO | **0,911** | **0,861** | **0,921** | **0,586** | 1 sa 56 dk |

![Temel model ve önerilen model karşılaştırması](../results/baseline_karsilastirma.png)

| Uygulama eşiğinde (güven ≥ 0,35) | Temel | v1 |
|---|---|---|
| Baretsiz recall | 0,691 | **0,863** |
| Baretli recall | 0,682 | **0,878** |
| Baretsiz → baretli karışma | %1,7 | **%1,3** |

Transfer öğrenme mAP50'yi 0,788'den 0,921'e (+13,3 puan), baretsiz recall'ı 0,691'den 0,863'e
(+17,2 puan) çıkardı. Sıfırdan eğitilen model ilk epoch'ta mAP50 0,06 ile başlıyor, 12. epoch'ta
0,81'e ulaşıyor; transfer öğrenmeli model ilk epoch'ta 0,82'den başlıyor. Precision farkının küçük,
recall farkının büyük olması dikkat çekicidir: sıfırdan model özellikle küçük başları **bulamıyor**.

**b) v1 ve v2 karşılaştırması** (`model/compare_v1_v2.py`):

| Test kümesi | Model | Precision | Recall | mAP50 | mAP50-95 | Baretsiz recall* | Baretli recall* | Baretsiz→baretli* |
|---|---|---|---|---|---|---|---|---|
| test_v1 (şantiye) | v1 | 0,911 | 0,861 | **0,921** | **0,586** | **0,863** | **0,878** | 12 (%1,3) |
| | v2 | **0,916** | 0,840 | 0,911 | 0,575 | 0,859 | 0,846 | 12 (%1,3) |
| test_yeni (yakın plan, sınıf, şantiye) | v1 | 0,825 | 0,593 | 0,642 | 0,309 | 0,346 | 0,810 | 57 |
| | v2 | **0,868** | **0,767** | **0,832** | **0,457** | **0,688** | **0,816** | **17** |

\* Uygulama eşiğinde (güven ≥ 0,35, IoU ≥ 0,5).

![v1 ve v2 karşılaştırması](../results/v1_v2_karsilastirma.png)

**Yorum:**
- Yeni dağılımda (test_yeni) v2 belirgin şekilde daha iyi: mAP50 +19 puan, baretsiz kişileri yakalama
  oranı iki katına (0,35 → 0,69) çıktı, baretsiz kişiyi "baretli" sanma 57'den 17'ye indi.
- Eski şantiye kümesinde (test_v1) v2 hafifçe geriledi: mAP50 −1,1 puan, baretli recall −3,2 puan.
  Ek veride baretsiz baş etiketi baretliden çok daha fazladır (eğitime 42.677 baş, 5.208 baret eklendi);
  model küçük baretlerde biraz daha temkinli hâle geldi. Baretsiz→baretli karışması değişmedi (12).
- Uygulama, şantiye dışında da (sınıf, ofis, sunum ortamı) kullanılabileceği için bu takas kabul
  edildi. v1 ağırlıkları saklandı; tek dosya değişikliğiyle geri dönülebilir.

**Son modelin (v2) test_v1 sınıf bazında sonuçları:**

| Sınıf | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| helmet (baretli) | 0,934 | 0,836 | 0,922 | 0,583 |
| head (baretsiz) | 0,898 | 0,844 | 0,899 | 0,567 |
| **Tümü** | **0,916** | **0,840** | **0,911** | **0,575** |

test_yeni'de sınıf bazında: baretli mAP50 0,868, baretsiz mAP50 0,796 (v1'de 0,818 ve 0,466).

**Uygulamaya yönelik ölçütler** (v2, test_v1, güven ≥ 0,35, IoU ≥ 0,5):

| Ölçüt | Değer |
|---|---|
| Baretsiz → baretli karışma oranı | 12 / 905 = **%1,3** |
| Görsel düzeyinde ihlal tespiti: doğruluk / recall / precision | %94,4 / %87,1 / %83,4 |
| Sayıların gerçek etiketle tam eşleştiği görsel oranı | %56,5 |
| Görsel başına ortalama mutlak sayım hatası | 0,87 kişi |
| Tahmin süresi (CPU) | yaklaşık 40–55 ms / görsel |

### 3.2 Grafikler ve görselleştirme [S3.2]

| Grafik | Dosya |
|---|---|
| Eğitim/doğrulama kayıp ve metrik eğrileri (v1, v2) | `results/egitim_egrileri.png`, `results/egitim_egrileri_v2.png` |
| Karışıklık matrisi (uygulama eşiğinde, v2) | `results/confusion_matrix_conf035.png` |
| Precision–Recall eğrisi (test_v1, v2) | `results/test_val/BoxPR_curve.png` |
| Temel model ve v1 karşılaştırması | `results/baseline_karsilastirma.png` |
| v1 ve v2 karşılaştırması (iki test kümesi) | `results/v1_v2_karsilastirma.png` |
| Veri kalitesi dağılımları | `results/data_quality.png` |
| Koşullara göre recall (v2) | `results/condition_analysis.png` |
| "Kontrol edin" eşiği seçimi | `results/threshold_analysis.png` |

![Karışıklık matrisi](../results/confusion_matrix_conf035.png)

Karışıklık matrisi (v2, test_v1):

| | Gerçek: baretli | Gerçek: baretsiz | Gerçek: arka plan |
|---|---|---|---|
| **Tahmin: baretli** | 2.444 | 12 | 192 |
| **Tahmin: baretsiz** | 22 | 777 | 71 |
| **Kaçırıldı** | 423 | 116 | – |

ROC eğrisi nesne tespitinde tanımlı değildir, çünkü doğru negatif (arka plan) sayılamaz. Bu yüzden
onun yerine Precision–Recall eğrisi verildi.

![PR eğrisi](../results/test_val/BoxPR_curve.png)

### 3.3 Görsel sonuçlar [S3.3]

Yeşil kutu = baretli, kırmızı kutu = baretsiz, turuncu kutu = model emin değil (3.6).

**Örnek tahminler** (rastgele seçilmiş 6 test görseli, v2):

![Örnek tahminler](../results/ornek_tahminler_grid.jpg)

**v1 ve v2 yan yana** (test_yeni'den, v1'in baretsiz kişileri "baretli" sandığı görseller):
v1 şapka, saç ve hatta çiçekleri baret sanarken v2 bu kişileri doğru biçimde baretsiz olarak işaretliyor.

![v1 ve v2 örnekleri](../results/v1_v2_ornekler.jpg)

**Başarısız örnekler:** `results/error_analysis/` klasöründe en çok hata yapılan 12 test görseli
yan yana verilmiştir (solda gerçek etiket, sağda tahmin). 3.5'teki Grad-CAM panelinde de
başarısız örnekler açıklanmıştır.

### 3.4 Hata analizi [S3.4]

**Sınıf bazında:** Hataların büyük çoğunluğu sınıf karışması değil, **kaçırmadır**: 34 karışmaya
karşılık 539 kaçırma vardır (v2, test_v1). Baretsiz sınıfında kaçırma oranı %12,8, baretli
sınıfında %14,6'dır.

**Görüntü koşullarına göre** (`model/condition_analysis.py`, v2, test_v1'deki her gerçek kutu):

![Koşullara göre doğru tespit oranı](../results/condition_analysis.png)

| Koşul | Grup | Baretli recall | Baretsiz recall | Yorum |
|---|---|---|---|---|
| **Ölçek** | küçük <20 px | **0,65** | **0,75** | En büyük hata kaynağı. Baretsizlerin %22,5'i kaçırılıyor |
| | orta 20–40 px | 0,89 | 0,90 | |
| | büyük ≥40 px | 0,94 | 0,90 | |
| **Işık** | karanlık (gri ort. <90) | **0,75** | **0,76** | Karanlıkta baretsizlerin %21'i kaçırılıyor (n=38) |
| | normal | 0,87 | 0,87 | |
| | parlak (>170) | 0,83 | 0,78 | n=23 |
| **Örtüşme** | tek başına | 0,85 | 0,87 | |
| | başka kutuyla örtüşen | 0,82 | 0,84 | Kalabalıkta üst üste binen başlar |
| **Kadraj / açı** | tam görünen | 0,86 | 0,87 | |
| | kenarda kesik | 0,78 | 0,79 | Kısmen görünen kişiler |
| **Kalabalık** | 1–3 kişi | 0,89 | 0,63 (n=19) | Az örnek; 3 kişi baretli sanıldı |
| | ≥10 kişi | 0,79 | 0,86 | Kalabalıkta küçük başlar artıyor |
| **Keskinlik** | düşük (<400) | 0,90 | 0,89 | Ters ilişki: aşağıya bakınız |
| | yüksek (>1500) | 0,80 | 0,82 | |

**Önemli notlar:**
- Keskinlik grafiği yanıltıcı bir ilişki gösteriyor: "bulanık" görünen görsellerde başarı daha
  yüksek. Bunun sebebi bulanıklığın kendisi değil. Laplace varyansı çok kenar içeren kalabalık ve
  karmaşık sahnelerde yükselir, yakın plan (az kişili) görsellerde düşüktür. Etkisi büyük ölçüde
  ölçek ve kalabalık etkisidir. Veri setinde gerçekten bulanık görsel yalnızca %0,3'tür.
- Gruplardaki n değerleri farklıdır. Karanlık sahnede 38, az kişili sahnede yalnızca 19 baretsiz
  kişi vardır; bu gruplardaki oranlar daha az güvenilirdir.
- Ortalama parlaklık, karanlık ışık ile koyu kıyafet/arka planı ayırt edemez. Bu nedenle "karanlık"
  grubu kısmen koyu renkli sahneleri de içerir.

**Dağılıma göre (v1 → v2):** v1'in en büyük zaafı, eğitim dağılımı dışındaki baretsiz kişilerdi:
test_yeni'de baretsizlerin yalnızca %35'ini bulabiliyordu. Ek veriyle bu oran %69'a çıktı (3.1).

**Hata türleri (nitel):**
1. Uzak ve küçük başlar kaçırılıyor (en çok hata).
2. Baret benzeri başlıklar: itfaiyeci başlıkları, şapkalar ve yuvarlak renkli nesneler "baret" sanılabiliyor (Grad-CAM örneği).
3. Karanlıkta başların kaçırılması.
4. Ayna yansıması dolgusundaki başların tespiti veya kaçırılması.
5. Veri setinde etiketlenmemiş gerçek başlar, "yanlış pozitif" olarak sayılıyor. Bu durum
   metrikleri gerçekte olduğundan biraz düşük gösterir.

### 3.5 Açıklanabilirlik ve sınırlılıklar [S3.5]

**Grad-CAM** [15] (`model/explain_gradcam.py`, v2). YOLO bir sınıflandırıcı değil dedektör olduğu
için yöntem şöyle uyarlandı:
1. Hedef skor olarak, NMS sonrası kalan tespitlerin aday konumlarındaki ilgili sınıf olasılıkları toplanır.
2. Bu skorun, tespitin geldiği ölçekteki özellik haritasına (P3/P4/P5) göre gradyanı alınır.
3. Kanal ağırlığı = gradyanın uzamsal ortalaması; CAM = ReLU(Σ ağırlık × aktivasyon).

![Grad-CAM paneli](../results/gradcam_panel.jpg)

| Satır | Durum | Gözlem |
|---|---|---|
| 1 | Başarılı, kalabalık şantiye (8 baretli, 3 baretsiz, tümü doğru) | Baretli haritası baretlerde, baretsiz haritası yüz ve saçta yoğunlaşıyor. |
| 2 | Başarısız: 68 baretliden 34'ü bulundu | Harita yalnızca yakındaki büyük baretlerde aktif. Uzaktaki küçük baretler özellik haritasında ayırt edilemiyor. |
| 3 | Zor koşul: gece sahnesi (1 baretli, 10 baretsiz; 9 baretsiz bulundu) | Model karanlıkta da baş bölgelerine odaklanabiliyor; tek baretli kaçırıldı. |
| 4 | Başarısız: itfaiyecilerin başlıkları "baret" sanıldı | Baretli haritası başlıklar üzerinde yoğun. Model "yuvarlak, sert görünümlü başlık" şeklini baret olarak öğrenmiş. |

**Sınırlılıklar:**
1. **Küçük nesneler:** 20 pikselden küçük başlarda baretli recall 0,65'e düşüyor. Uzaktan çekilmiş
   geniş şantiye fotoğraflarında ihlaller eksik sayılabilir.
2. **Karanlık ve zor ışık:** Karanlık sahnede recall 0,75 civarına düşüyor.
3. **Baret benzeri başlıklar:** Şapka, kask, itfaiyeci başlığı, kapüşon baretle karışabilir.
   Baretin doğru takılıp takılmadığı (çene kayışı vb.) ayırt edilmez.
4. **Takas:** v2 yeni dağılımda çok daha iyi, ama şantiye test kümesinde v1'e göre 1,1 puan geride.
5. **Etiket kalitesi:** Eksik etiketler ve ayna yansıması dolgusu hem eğitimi hem metrikleri etkiler.
6. **Kısa eğitim:** CPU nedeniyle v1 12, v2 6 epoch eğitildi; eğriler hâlâ yükseliyordu.

**Veri kayması (data drift) riski:** Bu risk projede gerçekten yaşandı. Yalnızca şantiye
fotoğraflarıyla eğitilen v1, iPhone'da çekilen yakın plan bir selfie'de yanıldı; yeni dağılımdan
ayrılan test kümesinde baretsiz kişilerin yalnızca %35'ini bulabiliyordu. Ek veriyle bu oran %69'a
çıktı. Yine de farklı ülkelerin baret modelleri, gece ve yağmur koşulları, sabit güvenlik
kamerası açıları eğitim verisinde az temsil ediliyor. **Telefonla farklı açılardan çekilmiş
fotoğraflarda başarının test kümelerindeki kadar yüksek olacağı varsayılmamalıdır.** Gerçek kullanıma
geçmeden önce hedef sahadan etiketli bir doğrulama seti toplanıp başarı yeniden ölçülmelidir.

### 3.6 Modelin emin olmadığı durumların gösterilmesi ("Kontrol edin" bandı) [S3.4, S3.5]

**Gözlem.** Uygulama (v1 ile) iPhone'da denenirken, iç mekânda yakından çekilmiş bir selfie'de baret
takmayan bir kişi **0,51 güvenle "baretli"** sınıflandırıldı. Bu bir veri kayması örneğidir.
Fotoğraf kişisel olduğu için projeye eklenmedi. İki önlem alındı: model ek veriyle v2'ye
güncellendi (3.1) ve aşağıdaki karar kuralı eklendi.

**Kural.** Güveni onay eşiğinin altında kalan **baretli** tespitler "güvenli" sayılmaz; turuncu
kutuyla **"Kontrol edin"** olarak gösterilir, toplam kişi sayısına girer ama uyum oranının
payına girmez. Görselde ihlal yoksa ve en az bir "kontrol edin" varsa durum
"Emin olunamayan kişi var, kontrol edin" olur. **Baretsiz** tespitler her güvende ihlal
sayılır (güvenlik önceliği).

**Eşik seçimi (yalnızca doğrulama kümesinde).** Seçim kuralı: doğru baretli tespitlerin en fazla
%10'u kontrole düşsün; bu sınır içinde baretsiz→baretli karışmalarını en çok yakalayan (eşitlikte
en düşük) eşik seçilsin. Kural ve eşik yalnızca doğrulama kümesi sonuçlarına bakılarak belirlendi
(v2 için birleşik doğrulama kümesi: 1.266 görsel); test kümeleri aşağıdaki tabloda yalnızca bir kez
değerlendirildi. Sonuç: **0,55** (v1 için de aynı kural 0,55'i vermişti; `model/threshold_analysis.py`).

![Eşik analizi](../results/threshold_analysis.png)

**Test kümelerindeki etkisi** (v2; eşik seçiminde kullanılmadı):

| Ölçüt | test_v1: bant yok | test_v1: bant var | test_yeni: bant yok | test_yeni: bant var |
|---|---|---|---|---|
| "Güvenli" denip gerçekte baretsiz kişi olan görsel | 18 / 603 (%3,0) | **8 / 396 (%2,0)** | 6 / 342 (%1,8) | **2 / 272 (%0,7)** |
| Baretsiz→baretli karışmalarının yakalananı | 0 / 12 | **9 / 12** | 0 / 17 | **2 / 17** |
| Baretli yanlış pozitiflerin yakalananı | 0 / 192 | **149 / 192** | 0 / 121 | **61 / 121** |
| Bedel: doğru baretlilerin "kontrol edin"e düşeni | 0 | 214 / 2.444 (%9) | 0 | 88 / 1.124 (%8) |
| Bedel: "kontrol edin" uyarısı alan görsel | 0 | 207 / 603 (%34) | 0 | 70 / 342 (%20) |

**Yorum.** Sistemin yanlışlıkla "güvenli" dediği görsellerin oranı şantiye kümesinde %3,0'dan
%2,0'a, yeni kümede %1,8'den %0,7'ye düştü. Bedel olarak, ihlal görülmeyen şantiye görsellerinin
yaklaşık üçte biri "kontrol edin" uyarısı alıyor; bunun nedeni kalabalık sahnelerde çoğu zaman en az
bir küçük, düşük güvenli baretin bulunmasıdır. Bu uyarı bir hata değil, bir insanın bakmasını ister.
mAP, precision ve recall gibi model metrikleri bu kuraldan etkilenmez; kural yalnızca uygulamanın
sonucu nasıl sunduğunu değiştirir. Bant, eğitim dağılımı dışındaki fotoğraflardaki hatayı tamamen
çözmez, yalnızca riskini azaltır.

---

## SORU 4 – Mobil Uygulama Geliştirme ve Model Entegrasyonu

### 4.1 Mobil uygulama tasarımı (UI) [S4.1]

Uygulama React Native + Expo (SDK 58) ile geliştirildi ve Android/iOS için tek kod tabanından çalışır.

| Ekran | İçerik |
|---|---|
| Ana ekran | Baret logosu, "BaretAsist" başlığı, kısa açıklama, Görsel Seç / Analizi Başlat butonları, analiz yeri seçimi (Bu cihazda / Sunucuda), sunucu modunda sunucu adresi ve bağlantı testi |
| Görsel seçme | Önizleme alanı, **Galeriden Seç** ve **Kamerayla Çek** butonları, analiz ve kaydetme |
| Analiz | Seçilen görsel soluk arka planda, dönen yükleme göstergesi; cihaz modunda ilk analizde model indirme yüzdesi |
| Sonuç | Durum bandı (yeşil: güvenli, kırmızı: ihlal, turuncu: kontrol edin, gri: kişi yok), kutuları çizilmiş görsel, renk açıklaması, toplam / baretli / baretsiz / kontrol edin / uyum oranı / süre kartları |

**Tasarım dili:**
- **Renk:** İş güvenliği sarısı (#F2A900) ana vurgu rengi, koyu lacivert-gri (#26313F) logo ve
  metin. Anlam taşıyan renkler üç: yeşil (#2E9E4B) baretli, kırmızı (#DC2828) baretsiz, turuncu
  (#D97706) "emin değil, kontrol edin" (3.6). Bu renkler backend'in görsele çizdiği kutu renkleriyle aynıdır.
- **Tipografi:** Sistem yazı tipi. Başlıkta 32 pt kalın, gövdede 15 pt, açıklamalarda 12–13 pt; tek hiyerarşi.
- **Düzen:** 20 piksel kenar boşluğu, 14–20 piksel yuvarlatılmış kartlar, 52 piksel yükseklikte dokunma hedefleri.

Ekran görüntüleri (`results/screenshots/`, 390×844 telefon boyutu, gerçek modelle):

| Ana ekran | Görsel seçme | Analiz | Sonuç (ihlal) | Sonuç (güvenli) | Hata |
|---|---|---|---|---|---|
| ![](../results/screenshots/01_ana_ekran.png) | ![](../results/screenshots/04_gorsel_onizleme.png) | ![](../results/screenshots/05_analiz_yukleniyor.png) | ![](../results/screenshots/06_sonuc_ihlal_ust.png) | ![](../results/screenshots/08_sonuc_guvenli.png) | ![](../results/screenshots/09_hata_sunucuya_ulasilamadi.png) |

Sunucu modu, uygulama telefon tarayıcısında doğrudan sunucudan açıldığında (ağ IP'siyle):

| Sunucudan açılan uygulama | Sunucuda analiz sonucu | Sunucu kapandığında |
|---|---|---|
| ![](../results/screenshots/14_sunucudan_acilan_ana_ekran.png) | ![](../results/screenshots/15_sunucu_modu_sonuc.png) | ![](../results/screenshots/16_sunucu_kapali_hata.png) |

Cihaz modu (sunucu kapalıyken):

| Ana ekran, mod seçimi | Model yükleniyor | Sonuç | "Kontrol edin" sonucu |
|---|---|---|---|
| ![](../results/screenshots/10_cihazda_mod_ana_ekran.png) | ![](../results/screenshots/11_cihazda_model_yukleniyor.png) | ![](../results/screenshots/12_cihazda_sonuc.png) | ![](../results/screenshots/13_cihazda_kontrol_edin.png) |

### 4.2 Kullanılabilirlik ve kullanıcı deneyimi (UX) [S4.2]

**Görüntü alma akışı:** Ana ekran → **Görsel Seç** → **Galeriden Seç** ya da **Kamerayla Çek**
(`expo-image-picker`) → önizleme → **Bu Görselle Analiz Et** → sonuç → **Yeni Görsel Analiz Et**.

**İzinler:**
- Galeri ve kamera izinleri ilk kullanımda istenir. `app.json` içinde Türkçe izin açıklamaları
  tanımlıdır (ör. "BaretAsist, analiz edilecek şantiye fotoğrafını çekebilmeniz için kameranızı kullanır.").
- Mikrofon izni istenmez.
- İzin reddedilirse kullanıcıya ayarlardan nasıl açacağı söylenir.

**Kullanıcı yönlendirmesi:**
- "Analizi Başlat" butonu görsel seçilmeden pasiftir.
- Seçim ekranında "kişilerin başları net görünmeli, uzaktan çekilen fotoğraflarda küçük başlar
  kaçırılabilir" uyarısı vardır. Bu uyarı, 3.4'teki hata analizinden doğrudan türetilmiştir.
- Sonuç ekranında kırmızı/yeşil (ve gerekiyorsa turuncu) renklerin anlamı açıkça yazılır.
  Model emin değilse kişi "güvenli" sayılmaz, "kontrol edin" denir (3.6). Sonucun bir yapay zekâ tahmini
  olduğu da belirtilir.
- Android geri tuşu ekranlar arasında doğru çalışır.

**Hata mesajları** (backend'in Türkçe `detail` mesajı doğrudan gösterilir):

| Durum | Kullanıcının gördüğü |
|---|---|
| Sunucuya ulaşılamıyor | "Sunucuya ulaşılamadı. Telefon ile bilgisayar aynı Wi-Fi ağında mı ve sunucu adresi doğru mu?" + **Tekrar Dene** |
| 60 sn zaman aşımı | "Sunucu zamanında yanıt vermedi…" |
| Görsel olmayan dosya (415) | "Desteklenmeyen dosya türü. jpg, png, webp veya bmp yükleyin." |
| Bozuk görsel (422) | "Görsel çözümlenemedi; dosya bozuk veya görsel değil." |
| 10 MB'tan büyük (413) | "Dosya 10 MB sınırını aşıyor." |
| Model yüklenmemiş (503) | Bağlantı testinde "Sunucu açık ama model yüklenmemiş" |
| İzin reddi | "Kamera izni verilmedi. Telefon ayarlarından … açıp tekrar deneyin." |

### 4.3 Modelin mobil tarafa entegrasyonu [S4.3]

Uygulama aynı kod tabanıyla iki çalışma modu sunar. Kullanıcı ana ekranda seçer:

| Mod | Model nerede çalışır? | Biçim | Nerede kullanılır? |
|---|---|---|---|
| **Sunucuda** | FastAPI sunucusu (PyTorch) | `best.pt` | Telefon tarayıcısı (uygulamayı sunucu kendisi sunar), Expo Go (iOS/Android) |
| **Bu cihazda (çevrimdışı)** | Telefonun tarayıcısı, **ONNX Runtime Web (WebAssembly)** | `best.onnx` | Web/PWA sürümü (iPhone Safari, Android Chrome; "Ana Ekrana Ekle" ile uygulama gibi) |

Expo Go'ya yerel bir ONNX/TFLite modülü eklenemediği için cihaz üzerinde çıkarım web/PWA
derlemesinde yapılır (`mobile/src/ondevice.web.ts`). iPhone'a yerel (native) bir uygulama
kurmak Apple geliştirici hesabı gerektirdiğinden bu yol tercih edildi.

**Cihazda çalışma.** Ön işleme (letterbox 416, dolgu 114, RGB/255, NCHW) ve son işleme
(eşik 0,35, sınıf bazında NMS 0,5, orijinal koordinata dönüş), 2.5'te Python'da doğrulanan
adımların TypeScript karşılığıdır. Görsel telefondan hiçbir yere gönderilmez. Model ilk analizde
bir kez indirilir: `.onnx` uzantısını servis etmeyen barındırma servislerinde de çalışsın diye
base64 metin olarak gelir ve telefonda yeniden baytlara çevrilir. Sonuç, sunucunun `/predict`
yanıtıyla aynı biçimde üretilir; sonuç ekranı iki modda da aynı koddur.

**Mod 1 – sunucuda: REST API ile çıkarım.**

```
Telefon (Expo)                             Sunucu (FastAPI + Uvicorn)
 Galeri/Kamera → görsel                     POST /predict (multipart, alan: file)
 FormData ile yükle  ─────────────────▶     tür/boyut kontrolü → OpenCV ile çöz
                                            letterbox 416 → RGB /255 → YOLOv8n (best.pt)
                                            NMS → sayım + uyum oranı → kutuları çiz
 Sonuç ekranı  ◀─────────────────────      JSON: sayılar + kutular + base64 JPEG
```

**Sunucu modunun avantajları:**
- Tek model dosyası tüm istemcilere hizmet eder. Model güncellemesi uygulama güncellemesi gerektirmez.
- Kutu çizimi ve sayım mantığı tek yerde (Python) tanımlıdır; telefon ve test kodu aynı sonucu görür.
- Şantiye senaryosunda bir saha bilgisayarı veya bulut sunucusu gerçekçidir.
- Bedeli: ağ bağlantısı gerekir (4.4'te ele alındı). Bu bedel, cihaz modu ile ortadan kaldırılır.

**Ön işlemenin eşleştirilmesi.** Telefon görseli **ham hâliyle** gönderir: kırpma,
yeniden boyutlandırma ve renk dönüşümü telefonda yapılmaz. Tüm ön işleme (BGR→RGB, letterbox 416,
/255) sunucuda, eğitimdekiyle aynı kodla yapılır. Böylece eğitim ile çıkarım arasında
ön işleme uyuşmazlığı oluşamaz. Kutular orijinal görsel koordinatlarında döndürülür.
Cihaz modunda aynı adımlar `best.onnx` için 2.5'teki tabloya göre telefonda uygulanır.
Sunucu ve cihaz modlarının aynı sonucu verdiği 11 görselde doğrulanmıştır (4.4).

**Sunucunun uygulamayı da sunması.** Uygulamanın web derlemesi `backend/web_app` klasöründedir ve
FastAPI bunu `/app` adresinde sunar (`/` adresi `/app/`'e yönlenir). Telefon tarayıcısında
`http://<bilgisayar-IP>:8000` açıldığında uygulama, kendi adresindeki `/health` uç noktasını sorgulayarak
sunucuyu otomatik bulur, **"Sunucuda"** moduna geçer ve sunucu adresini kendisi doldurur. Böylece
telefonda ek bir uygulama (Expo Go) ya da Node.js gerekmeden, yalnızca Python ile çalışan bir sunucu
bağlantısı kurulur. Sunumda bilgisayar ile telefonun aynı ağda olması için telefonun kişisel erişim
noktası kullanılabilir.

```
iPhone Safari ──http://<IP>:8000──▶ FastAPI ── /app/  → uygulama (HTML/JS)
                                            ── /health → sunucu ve model durumu
                                            ── /predict → YOLOv8n (v2) ile analiz, JSON + kutulu görsel
```

**API:** `GET /health` (model durumu), `POST /predict`, `GET /api` (uç nokta listesi). Swagger arayüzü `/docs` adresindedir.
Uygulamanın kendi istemci kodu (`mobile/src/api.ts`), uçtan uca testte derlenip canlı sunucuya
karşı çalıştırılmıştır.

### 4.4 Teknik çalışırlık ve performans [S4.4]

Ölçümler 2 vCPU'lu, GPU'suz Linux ortamında, sunucu ve istemci aynı makinedeyken yapıldı
(`results/performance.json`). Gerçek Wi-Fi ağında gidiş-dönüş süresine ağ gecikmesi eklenir.

| Ölçüm | Değer |
|---|---|
| Model çıkarım süresi (sunucu) | yaklaşık 40–55 ms / görsel |
| İstek gidiş-dönüş süresi (aynı makine, 30 istek) | ortanca 50 ms (46–64 ms) |
| Yanıt boyutu (kutulu JPEG dahil) | yaklaşık 63 KB |
| Backend bellek kullanımı (model yüklü) | 813 MB; 30 istekte tepe 825 MB (sızıntı yok) |
| Model dosyası | 6,5 MB (.pt) · 12,7 MB (.onnx) |
| Testler | Backend 14/14 · veri dönüşümü 5/5 · uçtan uca 3 görsel + 3 hata senaryosu · cihaz modu 11/11 · sunucu modu (ağ IP'siyle) 3/3 geçti |
| **Sunucu modu: telefon senaryosu** | Sunucu `0.0.0.0` üzerinde başlatıldı, uygulama makinenin ağ IP'siyle telefon boyutunda açıldı: sunucuyu kendiliğinden buldu, 3 görselin 3'ünde `/predict` isteği gitti, sonuçlar PyTorch ile aynı, telefona model indirilmedi; sunucu kapatılınca hata mesajı gösterildi (`tests/server_mode_web_test.py`) |
| Tarayıcıda arayüz testi | 9 ekranlık akışta JavaScript hatası yok |
| **Cihaz modu: sonuç eşleşmesi** | Sunucu kapalıyken 11 görselin **11'inde** sayılar ("kontrol edin" dahil) PyTorch ile birebir aynı (4032×3024 telefon fotoğrafı dahil) |
| Cihaz modu: tahmin süresi | iPhone Safari'de 145 ms (tek deneme); bu ortamdaki masaüstü Chrome'da 145–530 ms (tek iş parçacığı WebAssembly, makinenin yüküne göre değişiyor) |
| Cihaz modu: indirilen dosyalar | model 16,9 MB (base64) + çıkarım motoru 14,9 MB; ilk analizde bir kez |
| Cihaz modu: dış sunucuya istek | **Yok** (yalnızca sayfanın kendi dosyaları) |

Bellek kullanımının büyük kısmı modelden (6,5 MB) değil PyTorch kütüphanesinden gelir. Backend
ONNX Runtime'a geçirilirse bellek ve süre azalır (ONNX 31 ms, PyTorch 41 ms).

**Çevrimiçi/çevrimdışı senaryolar:**
- **Sunucu modu:** Telefon ile sunucu aynı yerel ağda (ör. telefonun kişisel erişim noktası) ya da sunucu internette olmalıdır.
  Bağlantı yoksa uygulama çökmez: "Sunucuya ulaşılamadı" mesajı ve Tekrar Dene butonu gösterilir.
  Ana ekrandaki "Bağlantıyı Test Et" ile önceden kontrol edilebilir.
- **Cihaz modu:** Sayfa ve model bir kez yüklendikten sonra analiz için ağ gerekmez; görsel
  telefondan çıkmaz. Sayfayı ilk kez açmak için internet gerekir (bu sürümde servis çalışanı ile
  önbellekleme yoktur).

**Gerçek cihaz testi:** Cihaz modu gerçek bir iPhone'da (Safari) açılıp fotoğraf analiz edildi; model
telefonda çalıştı ve uygulama tahmin süresini 145 ms gösterdi. Bu denemede görülen bir hata,
"kontrol edin" bandının eklenmesine yol açtı (3.6). Arayüz ve cihaz modu ayrıca aynı kodun web
derlemesiyle telefon boyutunda (Chrome) otomatik olarak test edildi. Android ve iOS paketleri hatasız
derlendi. Sunucu modu Expo Go ile gerçek telefonda henüz denenmedi; iPhone'da sistematik hız ve
bellek ölçümü yapılmadı.

### 4.5 Sonuç [S4.5]

- Kaggle Safety Helmet Detection veri seti incelendi, kalitesi ölçüldü, YOLO biçimine
  dönüştürüldü ve yakın kopyalar ayrılarak sızıntısız biçimde bölündü.
- YOLOv8n transfer öğrenmeyle GPU'suz ortamda eğitildi (v1). Sıfırdan eğitilen temel modele göre
  transfer öğrenme mAP50'yi 0,788'den 0,921'e, baretsiz recall'ı 0,691'den 0,863'e çıkardı.
- Gerçek iPhone denemesinde görülen veri kayması üzerine model, ikinci bir CC0 veri setinden 5.155
  görselle ince ayar yapılarak v2'ye güncellendi. Yakın plan / sınıf / şantiye test kümesinde mAP50
  0,642'den 0,832'ye, baretsiz recall 0,346'dan 0,688'e çıktı; şantiye test kümesinde mAP50 0,921'den
  0,911'e hafifçe geriledi.
- Son model (v2), şantiye test kümesinde mAP50 0,911, mAP50-95 0,575; baretsiz kişilerin yalnızca
  %1,3'ü baretli sanıldı.
- Hatalar küçük/uzak başlarda ve karanlık sahnelerde yoğunlaşıyor. Grad-CAM, modelin baret
  kubbesine baktığını ve baret benzeri yuvarlak başlıklarla yanılabildiğini gösterdi.
- Model ONNX'e aktarıldı ve PyTorch ile birebir aynı sonuç verdiği doğrulandı.
- FastAPI backend ve Expo mobil uygulaması uçtan uca bağlandı ve test edildi.
- Uygulamaya, modeli telefonun içinde (ONNX Runtime Web) çalıştıran sunucusuz bir mod eklendi;
  11 görselde sunucu ile birebir aynı sonucu verdi. iPhone'da gerçek kullanımda denendi.
- Modelin emin olmadığı baretli tespitler "kontrol edin" olarak gösterilerek yanlış "güvenli"
  kararları şantiye test kümesinde %3,0'dan %2,0'a, yeni test kümesinde %1,8'den %0,7'ye indirildi
  (eşik doğrulama kümesinde seçildi).

**Gelecek çalışmalar:**
1. GPU'da daha uzun eğitim (60+ epoch), 640 piksel ve YOLOv8s ile küçük nesne başarısının artırılması
2. Hedef sahadan telefonla çekilmiş etiketli fotoğraflarla ince ayar (veri kaymasına karşı; v2 ile başlandı)
3. Yerel uygulamada (Expo geliştirme derlemesi + ONNX Runtime Mobile / TFLite) cihaz üzerinde çıkarım; PWA için servis çalışanı ile tam çevrimdışı açılış
4. Canlı kamera / video akışı ve ihlal anında bildirim
5. Yelek, gözlük, eldiven gibi diğer KKD sınıfları

---

## Kaynakça

[1] T.C. Çalışma ve Sosyal Güvenlik Bakanlığı, "İnşaat Sektörü 2022 İstatistikleri," Güvenli İnşaat Portalı, 2023. [Çevrimiçi]. Erişim: https://guvenliinsaat.csgb.gov.tr/media/ydlhom2c/inşaat-sektörü-2022-istatistikleri.pdf

[2] International Labour Organization, "Nearly 3 million people die of work-related accidents and diseases," ILO News, Geneva, 26 Nov. 2023. [Çevrimiçi]. Erişim: https://www.ilo.org/resource/news/nearly-3-million-people-die-work-related-accidents-and-diseases

[3] M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, and A. Zisserman, "The PASCAL Visual Object Classes (VOC) Challenge," *Int. J. Comput. Vis.*, vol. 88, no. 2, pp. 303–338, 2010.

[4] T.-Y. Lin *et al.*, "Microsoft COCO: Common Objects in Context," in *Proc. ECCV*, 2014, pp. 740–755.

[5] Larxel (andrewmvd), "Safety Helmet Detection," Kaggle, 2020. [Çevrimiçi]. Erişim: https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection

[6] MakeML, "Hard Hat Workers Dataset." [Çevrimiçi]. Erişim: https://makeml.app/datasets/hard-hat-workers

[7] J. L. Pech-Pacheco, G. Cristóbal, J. Chamorro-Martínez, and J. Fernández-Valdivia, "Diatom autofocusing in brightfield microscopy: a comparative study," in *Proc. ICPR*, 2000, vol. 3, pp. 314–317.

[8] N. Krawetz, "Kind of Like That," *The Hacker Factor Blog*, Jan. 2013. [Çevrimiçi]. Erişim: https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html

[9] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," in *Proc. IEEE CVPR*, 2016, pp. 779–788.

[10] T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie, "Feature Pyramid Networks for Object Detection," in *Proc. IEEE CVPR*, 2017, pp. 2117–2125.

[11] S. Liu, L. Qi, H. Qin, J. Shi, and J. Jia, "Path Aggregation Network for Instance Segmentation," in *Proc. IEEE CVPR*, 2018, pp. 8759–8768.

[12] Z. Zheng, P. Wang, W. Liu, J. Li, R. Ye, and D. Ren, "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression," in *Proc. AAAI*, 2020, pp. 12993–13000.

[13] X. Li *et al.*, "Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection," in *Proc. NeurIPS*, 2020.

[14] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in *Proc. ICLR*, 2019.

[15] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," in *Proc. IEEE ICCV*, 2017, pp. 618–626.

[16] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023. [Çevrimiçi]. Erişim: https://github.com/ultralytics/ultralytics

[17] ONNX Runtime Developers, "ONNX Runtime," 2021. [Çevrimiçi]. Erişim: https://onnxruntime.ai

[18] S. Ramírez, "FastAPI." [Çevrimiçi]. Erişim: https://fastapi.tiangolo.com

[19] Expo, "Expo Documentation – ImagePicker." [Çevrimiçi]. Erişim: https://docs.expo.dev/versions/latest/sdk/imagepicker/

[20] muhammetzahitaydn (Kaggle kullanıcısı), "HardHat-Vest Dataset v3," Kaggle, 2023. [Çevrimiçi]. Erişim: https://www.kaggle.com/datasets/muhammetzahitaydn/hardhat-vest-dataset-v3

[21] L. Xie, "Hardhat," Harvard Dataverse, V1, 2019. doi: 10.7910/DVN/7CBGOS

[22] D. Peng, Z. Sun, Z. Chen, Z. Cai, L. Xie, and L. Jin, "Detecting Heads using Feature Refine Net and Cascaded Multi-scale Architecture," in *Proc. ICPR*, 2018, pp. 2528–2533.

---

## Ek A – Sunumda sorulabilecek sorular

### Model bir görüntü üzerinde nasıl tahmin yapıyor?
1. **Ön işleme:** Görsel en-boy oranı korunarak 416 piksele ölçeklenir, kenarları griyle doldurulur
   (letterbox), RGB'ye çevrilir ve 0–1 aralığına normalize edilir.
2. **Omurga:** Kenar, doku ve şekil özellikleri farklı ölçeklerde çıkarılır.
3. **Boyun (PAN-FPN):** Derin (anlamsal) ve sığ (ayrıntılı) özellikler birleştirilir. Bu adım küçük
   ve uzak baretler için önemlidir.
4. **Başlık:** Üç ölçekte (52×52, 26×26, 13×13) her hücre için kutu ve iki sınıf olasılığı üretilir.
   Toplam 3.549 aday çıkar.
5. **Son işleme:** Güveni 0,35'in altındaki adaylar atılır. **NMS**, aynı başı gösteren ve IoU'su
   0,5'ten büyük kutulardan yalnızca en güvenlisini bırakır. Kutular orijinal görsel boyutuna geri ölçeklenir.
6. **Sayım:** güveni ≥ 0,55 olan `helmet` = baretli; güveni 0,35–0,55 arası `helmet` = "kontrol edin";
   `head` = baretsiz. Uyum oranı = baretli / toplam × 100 (emin olunmayanlar paydaya girer, paya girmez).

### Precision, Recall ve mAP ne anlama geliyor?
- **IoU:** Tahmin kutusu ile gerçek kutunun kesişim alanı / birleşim alanı. IoU ≥ 0,5 ise tahmin doğru konumda sayılır.
- **Precision** = TP / (TP + FP): Modelin "baretsiz" dediklerinin ne kadarı gerçekten baretsiz?
  Düşükse gereksiz alarm üretir.
- **Recall** = TP / (TP + FN): Gerçekte baretsiz olanların ne kadarı yakalandı? İş güvenliğinde
  daha kritiktir, çünkü kaçırılan ihlal gerçek bir risktir.
- **AP:** Güven eşiği değiştikçe çizilen Precision–Recall eğrisinin altındaki alan.
- **mAP50:** IoU 0,5 eşiğinde sınıfların AP ortalaması.
- **mAP50-95:** IoU 0,50'den 0,95'e kadar 10 eşikte AP ortalaması. Kutuların ne kadar sıkı
  oturduğunu da ölçer; her zaman mAP50'den düşüktür.
- **Karışıklık matrisi:** "Arka plan" satırı kaçırılan nesneleri, "arka plan" sütunu boşluğa
  yapılan yanlış tespitleri gösterir.

### Backend neden FastAPI ile geliştirildi?
- Model Python'da (PyTorch/Ultralytics) çalışır. Backend'in de Python olması ek bir köprü katmanını gereksiz kılar.
- Dosya yükleme (`UploadFile`), Pydantic ile otomatik doğrulama ve yanıt şeması hazır gelir.
- `/docs` adresinde otomatik Swagger arayüzü oluşur; sunumda API canlı denenebilir.
- Asenkron (ASGI) yapısı ve Uvicorn ile hafiftir.
- Model uygulama açılırken bir kez belleğe yüklenir; her istekte yeniden yüklenmez.

### API özeti

`GET /health` → model durumu · `POST /predict` (multipart, alan adı `file`) → `hard_hat_workers1108.png` için gerçek yanıt (kısaltılmış):

```json
{
  "total_heads": 5, "with_helmet": 2, "without_helmet": 3, "uncertain": 0,
  "compliance_rate": 40.0, "safety_status": "violation",
  "image_width": 416, "image_height": 416, "inference_ms": 40.0,
  "detections": [{"class": "head", "label_tr": "Baretsiz", "confidence": 0.85, "bbox": [156, 113, 187, 150], "uncertain": false}, "... (toplam 5)"],
  "annotated_image": "<base64 JPEG>"
}
```

| Durum | HTTP kodu |
|---|---|
| Başarılı | 200 |
| Boş dosya | 400 |
| 10 MB'tan büyük dosya | 413 |
| Görsel olmayan dosya türü | 415 |
| Bozuk görsel / eksik alan | 422 |
| Tahmin sırasında beklenmeyen hata | 500 |
| Model dosyası yok / yüklenemedi | 503 |

### Sistemin avantajları
- Hafif ve hızlı: 6,5 MB'lık model GPU olmadan görsel başına yaklaşık 40 ms'de çalışır.
- Kişi bazında sonuç: kaç kişinin ve kimin baretsiz olduğu kutularla gösterilir.
- Sınıflar nadiren karışır (%1,3).
- Tekrarlanabilir süreç: veri inceleme, dönüşüm, eğitim, değerlendirme, dışa aktarma ve açıklanabilirlik scriptlerinin hepsi mevcut; sızıntı otomatik test ediliyor.
- Modüler mimari: model değişse bile backend ve mobil uygulama değişmeden çalışır.
