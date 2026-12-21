"""BaretAsist FastAPI uygulaması.

Çalıştırma (backend/ klasöründen):
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .detector import HelmetDetector, ModelNotLoadedError, decode_image, draw, encode_jpeg_b64, summarize
from .schemas import HealthResponse, PredictResponse

detector = HelmetDetector(config.MODEL_PATH)


@asynccontextmanager
async def lifespan(_: FastAPI):
    detector.load()
    if detector.ready:
        print(f"[BaretAsist] Model yüklendi: {detector.model_path} sınıflar={detector.class_names}")
        if WEB_APP_READY:
            print("[BaretAsist] Mobil uygulama: telefonda http://<bu-bilgisayarın-IP-adresi>:8000 adresini açın")
    else:
        print(f"[BaretAsist] UYARI: {detector.load_error}")
    yield


app = FastAPI(
    title="BaretAsist API",
    description="YOLOv8n ile iş güvenliği baret tespiti",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Mobil uygulamanın web derlemesi varsa /app adresinde sunulur (telefon tarayıcısından açılır).
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
WEB_APP_READY = (config.WEB_APP_DIR / "index.html").is_file()
if WEB_APP_READY:
    app.mount("/app", StaticFiles(directory=config.WEB_APP_DIR, html=True), name="web_app")


@app.get("/", tags=["genel"], include_in_schema=False)
def root():
    if WEB_APP_READY:
        return RedirectResponse(url="/app/")
    return api_info()


@app.get("/api", tags=["genel"])
def api_info():
    return {"name": "BaretAsist API", "docs": "/docs", "health": "/health", "predict": "POST /predict",
            "web_app": "/app/" if WEB_APP_READY else None}


@app.get("/health", response_model=HealthResponse, tags=["genel"])
def health():
    return HealthResponse(
        status="ok" if detector.ready else "model_not_loaded",
        model_loaded=detector.ready,
        model_path=str(detector.model_path),
        classes=list(detector.class_names.values()),
        detail=detector.load_error,
    )


@app.post("/predict", response_model=PredictResponse, response_model_by_alias=True, tags=["tahmin"])
async def predict(file: UploadFile = File(..., description="Şantiye/işçi görseli (jpg, png, webp, bmp)")):
    if not detector.ready:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"Model hazır değil: {detector.load_error}")

    ext = Path(file.filename or "").suffix.lower()
    ctype = (file.content_type or "").lower()
    if ext not in config.ALLOWED_EXTENSIONS and ctype not in config.ALLOWED_CONTENT_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            detail="Desteklenmeyen dosya türü. jpg, png, webp veya bmp yükleyin.")

    data = await file.read(config.MAX_FILE_BYTES + 1)
    if len(data) == 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Dosya boş.")
    if len(data) > config.MAX_FILE_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"Dosya {config.MAX_FILE_MB:g} MB sınırını aşıyor.")

    image = decode_image(data)
    if image is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail="Görsel çözümlenemedi; dosya bozuk veya görsel değil.")

    try:
        detections, ms = detector.predict(image)
    except ModelNotLoadedError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Tahmin hatası: {exc}") from exc

    annotated = draw(image, detections)
    h, w = image.shape[:2]
    return {
        **summarize(detections),
        "image_width": w,
        "image_height": h,
        "inference_ms": round(ms, 1),
        "detections": [
            {"class": d.cls, "label_tr": d.label_tr, "confidence": d.confidence, "bbox": d.bbox,
             "uncertain": d.uncertain}
            for d in detections
        ],
        "annotated_image": encode_jpeg_b64(annotated),
    }
