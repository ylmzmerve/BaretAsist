"""Ön işleme denemeleri: histogram eşitleme, CLAHE ve medyan filtre.

Son model (v2, model/weights/best.pt) test_v1 kümesinde (750 görsel) dört kez değerlendirilir:
orijinal görseller ve aynı görsellerin üç farklı ön işlemeden geçmiş hâli. Model yeniden
eğitilmez; soru şudur: bu işlemleri uygulamada (çıkarımdan önce) yapmak başarıyı artırır mı?

Not: Bu deney karar verildikten sonra, raporu desteklemek için yapıldı; test kümesi model veya
eşik seçiminde kullanılmadı.
"""
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "yolo"
WORK = Path("/tmp/preprocess_ablation")
OUT = ROOT / "results" / "preprocess_ablation.json"


def global_he(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def median3(img):
    return cv2.medianBlur(img, 3)


VARIANTS = {"orijinal": None, "histogram_esitleme": global_he, "clahe": clahe, "medyan_3x3": median3}


def contrast(img):
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std())


def main():
    model = YOLO(str(ROOT / "model" / "weights" / "best.pt"))
    images = sorted((SRC / "images" / "test").glob("*"))
    results = {}
    for name, fn in VARIANTS.items():
        d = WORK / name
        if d.exists():
            shutil.rmtree(d)
        (d / "images").mkdir(parents=True)
        os.symlink(SRC / "labels" / "test", d / "labels")
        cons = []
        for p in images:
            img = cv2.imread(str(p))
            out = img if fn is None else fn(img)
            cons.append(contrast(out))
            cv2.imwrite(str(d / "images" / (p.stem + ".png")), out)
        yaml = d / "data.yaml"
        yaml.write_text(f"path: {d}\ntrain: images\nval: images\ntest: images\nnc: 2\nnames:\n  0: helmet\n  1: head\n")
        m = model.val(data=str(yaml), split="test", imgsz=416, batch=16, device="cpu", plots=False,
                      verbose=False, project=str(WORK), name="_val", exist_ok=True)
        b = m.box
        per = {["helmet", "head"][int(c)]: {"recall": round(float(b.r[i]), 4), "mAP50": round(float(b.ap50[i]), 4)}
               for i, c in enumerate(b.ap_class_index)}
        results[name] = {"precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
                         "mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4),
                         "per_class": per, "median_contrast": round(float(np.median(cons)), 1)}
        print(name, results[name], flush=True)
    OUT.write_text(json.dumps({"model": "v2 (best.pt)", "test_set": "test_v1 (750)", "results": results},
                              ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
