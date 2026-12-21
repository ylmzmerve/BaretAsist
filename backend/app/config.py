"""Uygulama ayarları. Tüm değerler ortam değişkenleriyle değiştirilebilir."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
PROJECT_DIR = BASE_DIR.parent                               # BaretAsist/

# Mobil uygulamanın web derlemesi (mobile: npm run build:web:backend). Klasör varsa backend
# uygulamayı /app adresinde sunar: telefon tarayıcıdan http://<bilgisayar-IP>:8000 açar, analiz bu sunucuda yapılır.
WEB_APP_DIR = Path(os.getenv("WEB_APP_DIR", BASE_DIR / "web_app"))

# Eğitilmiş model ağırlığı (varsayılan: model/weights/best.pt)
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_DIR / "model" / "weights" / "best.pt"))

# Tahmin eşikleri
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.35"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.5"))
IMG_SIZE = int(os.getenv("IMG_SIZE", "416"))

# "Emin değil" bandı: güveni bu değerin altında kalan BARETLİ tespitler güvenli sayılmaz,
# "Kontrol edin" olarak işaretlenir. Baretsiz tespitler her güvende ihlal sayılır (güvenlik önceliği).
# 0.55 değeri test kümesine dokunmadan doğrulama kümesinde seçildi (model/threshold_analysis.py).
HELMET_CONFIRM_THRESHOLD = float(os.getenv("HELMET_CONFIRM_THRESHOLD", "0.55"))

# Yükleme kısıtları
MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", "10"))
MAX_FILE_BYTES = int(MAX_FILE_MB * 1024 * 1024)
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Sınıf anlamları: helmet = baretli kafa, head = baretsiz kafa
CLASS_INFO = {
    "helmet": {"label_tr": "Baretli", "color_bgr": (60, 180, 75)},    # yeşil
    "head": {"label_tr": "Baretsiz", "color_bgr": (40, 40, 220)},     # kırmızı
}
UNCERTAIN_INFO = {"label_tr": "Kontrol edin", "color_bgr": (6, 119, 217)}  # turuncu (#D97706)
