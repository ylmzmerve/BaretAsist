"""Backend testleri.  Çalıştırma (backend/ klasöründen):  pytest -v

Gerçek model (model/weights/best.pt) ve gerçek test görselleri kullanılır; sahte tahmin yoktur.
Test görselleri dataset/yolo/images/test altından alınır, yoksa tests/samples kullanılır.
"""
from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.detector import Detection, summarize
from app.main import app, detector

ROOT = config.PROJECT_DIR


def sample_images(n=3):
    for d in (ROOT / "dataset" / "yolo" / "images" / "test", ROOT / "backend" / "tests" / "samples"):
        if d.is_dir():
            files = sorted(p for p in d.iterdir() if p.suffix.lower() in config.ALLOWED_EXTENSIONS)
            if files:
                return files[:n]
    return []


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # lifespan çalışır → model yüklenir
        yield c


needs_model = pytest.mark.skipif(not config.MODEL_PATH.is_file(), reason="best.pt yok")


# ---------------------------------------------------------------- saf mantık
def _d(cls, uncertain=False):
    return Detection(cls=cls, label_tr="", confidence=0.5 if uncertain else 0.9, bbox=[0, 0, 1, 1], uncertain=uncertain)


def test_summarize_counts_and_rate():
    s = summarize([_d("helmet"), _d("helmet"), _d("helmet"), _d("head")])
    assert (s["total_heads"], s["with_helmet"], s["without_helmet"]) == (4, 3, 1)
    assert s["compliance_rate"] == 75.0 and s["safety_status"] == "violation"


def test_summarize_uncertain_is_not_safe():
    # 2 kesin baretli + 1 emin olunmayan: güvenli DEĞİL, kontrol gerekir; uyum oranının payına girmez
    s = summarize([_d("helmet"), _d("helmet"), _d("helmet", uncertain=True)])
    assert (s["total_heads"], s["with_helmet"], s["uncertain"], s["without_helmet"]) == (3, 2, 1, 0)
    assert s["safety_status"] == "needs_check" and s["compliance_rate"] == 66.7
    # ihlal varsa durum her zaman ihlal
    assert summarize([_d("helmet", uncertain=True), _d("head")])["safety_status"] == "violation"


def test_uncertain_threshold_applied(client):
    """Gerçek modelle: eşiğin altındaki baretli tespitler işaretlenir, üstündekiler işaretlenmez."""
    if not detector.ready:
        pytest.skip("model yok")
    for f in sample_images(3):
        dets, _ = detector.predict(cv2.imread(str(f)))
        for d in dets:
            assert d.uncertain == (d.cls == "helmet" and d.confidence < config.HELMET_CONFIRM_THRESHOLD)
            if d.uncertain:
                assert d.label_tr == "Kontrol edin"


def test_summarize_all_safe_and_empty():
    assert summarize([_d("helmet")])["safety_status"] == "safe"
    e = summarize([])
    assert e["total_heads"] == 0 and e["compliance_rate"] is None and e["safety_status"] == "no_person"


# ---------------------------------------------------------------- model / API
@needs_model
def test_model_loads(client):
    assert detector.ready, detector.load_error
    assert set(detector.class_names.values()) == {"helmet", "head"}
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] is True


@needs_model
def test_predict_real_images(client):
    files = sample_images(3)
    assert len(files) >= 3, "En az 3 test görseli gerekli"
    for f in files:
        mime = "image/png" if f.suffix.lower() == ".png" else "image/jpeg"
        r = client.post("/predict", files={"file": (f.name, f.read_bytes(), mime)})
        assert r.status_code == 200, r.text
        body = r.json()
        # sayımlar tespit listesiyle tutarlı olmalı
        dets = body["detections"]
        assert body["with_helmet"] == sum(d["class"] == "helmet" and not d["uncertain"] for d in dets)
        assert body["uncertain"] == sum(d["uncertain"] for d in dets)
        assert body["without_helmet"] == sum(d["class"] == "head" for d in dets)
        assert body["total_heads"] == len(dets)
        if body["total_heads"]:
            assert body["compliance_rate"] == round(100 * body["with_helmet"] / body["total_heads"], 1)
        img = cv2.imread(str(f))
        assert (body["image_width"], body["image_height"]) == (img.shape[1], img.shape[0])
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            assert 0 <= x1 < x2 <= img.shape[1] and 0 <= y1 < y2 <= img.shape[0]
            assert config.CONF_THRESHOLD <= d["confidence"] <= 1
        # dönen görsel geçerli bir JPEG olmalı ve boyutu korunmalı
        ann = cv2.imdecode(np.frombuffer(base64.b64decode(body["annotated_image"]), np.uint8), cv2.IMREAD_COLOR)
        assert ann is not None and ann.shape[:2] == img.shape[:2]


# ---------------------------------------------------------------- hatalı yüklemeler
@needs_model
def test_reject_wrong_type(client):
    r = client.post("/predict", files={"file": ("notlar.txt", b"merhaba", "text/plain")})
    assert r.status_code == 415


@needs_model
def test_reject_empty_file(client):
    r = client.post("/predict", files={"file": ("bos.jpg", b"", "image/jpeg")})
    assert r.status_code == 400


@needs_model
def test_reject_corrupt_image(client):
    r = client.post("/predict", files={"file": ("bozuk.jpg", b"\xff\xd8\xff" + b"0" * 500, "image/jpeg")})
    assert r.status_code == 422


@needs_model
def test_reject_too_large(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_FILE_BYTES", 1000)
    r = client.post("/predict", files={"file": ("buyuk.jpg", b"\xff" * 2000, "image/jpeg")})
    assert r.status_code == 413


def test_missing_file_field(client):
    r = client.post("/predict")
    assert r.status_code in (422, 503)


def test_model_missing_returns_503(monkeypatch, client):
    monkeypatch.setattr(detector, "model", None)
    monkeypatch.setattr(detector, "load_error", "test: model yok")
    r = client.post("/predict", files={"file": ("a.jpg", b"123", "image/jpeg")})
    assert r.status_code == 503
    assert client.get("/health").json()["model_loaded"] is False


# ---------------------------------------------------------------- mobil uygulamanın sunucudan sunulması
from app import main as main_module  # noqa: E402

needs_web = pytest.mark.skipif(not main_module.WEB_APP_READY, reason="backend/web_app yok (npm run build:web:backend)")


@needs_web
def test_root_redirects_to_web_app(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/app/"
    page = client.get("/app/")
    assert page.status_code == 200 and "BaretAsist" in page.text
    assert client.get("/api").json()["web_app"] == "/app/"


@needs_web
def test_web_app_assets_have_correct_types(client):
    wasm = client.get("/app/ort/ort-wasm-simd-threaded.wasm")
    assert wasm.status_code == 200 and wasm.headers["content-type"].startswith("application/wasm")
    mjs = client.get("/app/ort/ort-wasm-simd-threaded.mjs")
    assert mjs.status_code == 200 and "javascript" in mjs.headers["content-type"]
    assert client.get("/app/model/best.b64.txt").status_code == 200
