"""Tek bir görsel veya klasör üzerinde tahmin yapar, kutuları çizer ve özet yazdırır.

Backend ile aynı çizim/özet mantığını kullanır (backend/app/detector.py).

Kullanım:
    python model/predict.py --source ornek.jpg
    python model/predict.py --source dataset/yolo/images/test --limit 10 --out results/predictions
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app.detector import HelmetDetector, draw, summarize  # noqa: E402

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=ROOT / "model" / "weights" / "best.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "predictions")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    det = HelmetDetector(args.weights)
    det.load()
    if not det.ready:
        sys.exit(det.load_error)

    files = [args.source] if args.source.is_file() else sorted(
        p for p in args.source.iterdir() if p.suffix.lower() in IMG_EXT)
    if args.limit:
        files = files[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"Atlandı (okunamadı): {f}")
            continue
        dets, ms = det.predict(img)
        cv2.imwrite(str(args.out / f"{f.stem}_pred.jpg"), draw(img, dets))
        print(f.name, json.dumps({**summarize(dets), "inference_ms": round(ms, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
