"""YOLOv8 modelini yükleyen, tahmin yapan ve sonuçları özetleyen katman."""
from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config


class ModelNotLoadedError(RuntimeError):
    pass


@dataclass
class Detection:
    cls: str
    label_tr: str
    confidence: float
    bbox: list[int]  # [x1, y1, x2, y2] piksel, orijinal görüntü koordinatlarında
    uncertain: bool = False  # düşük güvenli "baretli" → "Kontrol edin"


def summarize(detections: list[Detection]) -> dict:
    """Tespitlerden sayısal özet üretir. Saf fonksiyon: test edilebilir.

    Emin olunmayan (düşük güvenli baretli) kişiler güvenli sayılmaz: toplamda yer alır,
    uyum oranının payına girmez; ihlal yoksa durum "needs_check" olur.
    """
    with_helmet = sum(1 for d in detections if d.cls == "helmet" and not d.uncertain)
    uncertain = sum(1 for d in detections if d.uncertain)
    without_helmet = sum(1 for d in detections if d.cls == "head")
    total = with_helmet + uncertain + without_helmet
    compliance = round(100.0 * with_helmet / total, 1) if total else None
    if total == 0:
        status = "no_person"
    elif without_helmet > 0:
        status = "violation"
    elif uncertain > 0:
        status = "needs_check"
    else:
        status = "safe"
    return {
        "total_heads": total,
        "with_helmet": with_helmet,
        "without_helmet": without_helmet,
        "uncertain": uncertain,
        "compliance_rate": compliance,
        "safety_status": status,
    }


def draw(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Baretli = yeşil, baretsiz = kırmızı, emin olunmayan = turuncu kutu çizer."""
    out = image.copy()
    h, w = out.shape[:2]
    thick = max(2, round(min(h, w) / 300))
    font_scale = max(0.4, min(h, w) / 900)
    for d in detections:
        info = config.UNCERTAIN_INFO if d.uncertain else config.CLASS_INFO.get(d.cls, {})
        color = info.get("color_bgr", (200, 200, 200))
        x1, y1, x2, y2 = d.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        text = f"{d.label_tr} {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = y1 - 4 if y1 - th - 6 > 0 else y1 + th + 6
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty + base - 2), color, -1)
        cv2.putText(out, text, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def encode_jpeg_b64(image: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Görsel JPEG olarak kodlanamadı")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class HelmetDetector:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.model = None
        self.class_names: dict[int, str] = {}
        self.load_error: str | None = None

    def load(self) -> None:
        if not self.model_path.is_file():
            self.load_error = f"Model dosyası bulunamadı: {self.model_path}"
            return
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.model_path))
            self.class_names = dict(self.model.names)
            missing = {"helmet", "head"} - set(self.class_names.values())
            if missing:
                self.model = None
                self.load_error = f"Modelde beklenen sınıflar yok: {sorted(missing)}"
                return
            # Isınma tahmini: ilk istek gecikmesini azaltır, modelin çalıştığını doğrular
            self.model.predict(np.zeros((config.IMG_SIZE, config.IMG_SIZE, 3), np.uint8),
                               imgsz=config.IMG_SIZE, verbose=False)
            self.load_error = None
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.load_error = f"Model yüklenemedi: {exc}"

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, image: np.ndarray) -> tuple[list[Detection], float]:
        if not self.ready:
            raise ModelNotLoadedError(self.load_error or "Model yüklenmedi")
        t0 = time.perf_counter()
        result = self.model.predict(image, imgsz=config.IMG_SIZE, conf=config.CONF_THRESHOLD,
                                    iou=config.IOU_THRESHOLD, verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000
        dets: list[Detection] = []
        boxes = result.boxes
        for xyxy, conf, cls_id in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                                      boxes.cls.cpu().numpy().astype(int)):
            name = self.class_names.get(int(cls_id), str(cls_id))
            if name not in config.CLASS_INFO:
                continue
            unsure = name == "helmet" and float(conf) < config.HELMET_CONFIRM_THRESHOLD
            dets.append(Detection(
                cls=name,
                label_tr=config.UNCERTAIN_INFO["label_tr"] if unsure else config.CLASS_INFO[name]["label_tr"],
                confidence=round(float(conf), 3),
                bbox=[int(round(v)) for v in xyxy.tolist()],
                uncertain=unsure,
            ))
        dets.sort(key=lambda d: (d.bbox[0], d.bbox[1]))
        return dets, ms
