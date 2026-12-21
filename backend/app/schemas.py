from typing import Literal, Optional

from pydantic import BaseModel, Field


class DetectionOut(BaseModel):
    model_config = {"populate_by_name": True}

    class_: Literal["helmet", "head"] = Field(alias="class", serialization_alias="class")
    label_tr: str
    confidence: float
    bbox: list[int] = Field(description="[x1, y1, x2, y2] piksel")
    uncertain: bool = Field(False, description="Düşük güvenli baretli tespit: güvenli sayılmaz, kontrol edilmeli")


class PredictResponse(BaseModel):
    total_heads: int
    with_helmet: int
    without_helmet: int
    uncertain: int = Field(description="Emin olunmayan kişi sayısı (düşük güvenli baretli tespit)")
    compliance_rate: Optional[float] = Field(description="Baret uyum oranı (%), kişi yoksa null")
    safety_status: Literal["safe", "violation", "needs_check", "no_person"]
    image_width: int
    image_height: int
    inference_ms: float
    detections: list[DetectionOut]
    annotated_image: str = Field(description="Kutuları çizilmiş görselin base64 JPEG hâli")


class HealthResponse(BaseModel):
    status: Literal["ok", "model_not_loaded"]
    model_loaded: bool
    model_path: str
    classes: list[str]
    detail: Optional[str] = None
