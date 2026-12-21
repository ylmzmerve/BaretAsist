"""Modeli ONNX formatına aktarır ve PyTorch (.pt) modeliyle birebir aynı sonucu verdiğini doğrular.

Doğrulama, Ultralytics'e hiç dokunmadan yalnızca onnxruntime + OpenCV + NumPy ile yapılır.
Böylece başka bir platforma (mobil, C++, Java) taşınırken uygulanması gereken ön işleme ve
son işleme adımları açıkça tanımlanmış ve test edilmiş olur:

  Ön işleme : BGR→RGB, en-boy oranı korunarak 416'ya ölçekleme, kenarlara (114,114,114) gri
              dolgu (letterbox, ortalanmış), /255 ile [0,1] float32, HWC→CHW, batch boyutu ekle
              → giriş tensörü [1, 3, 416, 416]
  Çıktı     : [1, 6, 3549]  (3549 aday = 52²+26²+13²; her aday için cx, cy, w, h, p_helmet, p_head)
  Son işleme: sınıf skoru = max(p_helmet, p_head); skor ≥ 0.35; sınıf bazında NMS (IoU 0.5);
              kutuları letterbox'tan orijinal görsel koordinatlarına geri çevir

Kullanım:  python model/export.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PT = ROOT / "model" / "weights" / "best.pt"
ONNX = ROOT / "model" / "weights" / "best.onnx"
IMGSZ, CONF, IOU = 416, 0.35, 0.5
NAMES = ["helmet", "head"]


def letterbox(img, size=IMGSZ):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    top, left = round((size - nh) / 2 - 0.1), round((size - nw) / 2 - 0.1)
    out = cv2.copyMakeBorder(resized, top, size - nh - top, left, size - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, left, top


def preprocess(bgr):
    lb, r, dx, dy = letterbox(bgr)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return x.transpose(2, 0, 1)[None], r, dx, dy


def postprocess(out, r, dx, dy, w, h):
    p = out[0].T                                  # (3549, 6)
    scores = p[:, 4:].max(1)
    cls = p[:, 4:].argmax(1)
    keep = scores >= CONF
    p, scores, cls = p[keep], scores[keep], cls[keep]
    xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                     p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    dets = []
    for c in np.unique(cls):
        m = cls == c
        b, s = xyxy[m], scores[m]
        idx = cv2.dnn.NMSBoxes([[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in b.tolist()], s.tolist(), CONF, IOU)
        for i in np.array(idx).flatten():
            x1, y1, x2, y2 = b[i]
            x1, x2 = np.clip([(x1 - dx) / r, (x2 - dx) / r], 0, w)
            y1, y2 = np.clip([(y1 - dy) / r, (y2 - dy) / r], 0, h)
            dets.append((int(c), float(x1), float(y1), float(x2), float(y2), float(s[i])))
    return dets


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u else 0


def main():
    from ultralytics import YOLO
    import onnxruntime as ort

    pt_model = YOLO(str(PT))
    if not ONNX.exists():
        pt_model.export(format="onnx", imgsz=IMGSZ, opset=17, simplify=True, dynamic=False)

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    inp, outp = sess.get_inputs()[0], sess.get_outputs()[0]

    test_dir = ROOT / "dataset" / "yolo" / "images" / "test"
    files = sorted(test_dir.iterdir()) if test_dir.is_dir() else sorted((ROOT / "backend" / "tests" / "samples").iterdir())
    n_img = n_same_counts = 0
    matched = total_pt = total_onnx = 0
    max_coord_diff = max_conf_diff = 0.0
    t_onnx = t_pt = 0.0
    for f in files:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        x, r, dx, dy = preprocess(img)
        out = sess.run([outp.name], {inp.name: x})[0]
        od = postprocess(out, r, dx, dy, w, h)
        t_onnx += time.perf_counter() - t0
        t0 = time.perf_counter()
        res = pt_model.predict(img, imgsz=IMGSZ, conf=CONF, iou=IOU, verbose=False)[0]
        t_pt += time.perf_counter() - t0
        pd = [(int(c), *b, float(s)) for b, s, c in zip(res.boxes.xyxy.numpy().tolist(),
                                                     res.boxes.conf.numpy(), res.boxes.cls.numpy())]
        n_img += 1
        total_pt += len(pd)
        total_onnx += len(od)
        same = all(sum(d[0] == c for d in pd) == sum(d[0] == c for d in od) for c in (0, 1))
        n_same_counts += same
        used = set()
        for a in pd:
            best, bj = 0, -1
            for j, b in enumerate(od):
                if j not in used and b[0] == a[0]:
                    v = iou(a[1:5], b[1:5])
                    if v > best:
                        best, bj = v, j
            if bj >= 0 and best > 0.9:
                used.add(bj)
                matched += 1
                max_coord_diff = max(max_coord_diff, max(abs(p - q) for p, q in zip(a[1:5], od[bj][1:5])))
                max_conf_diff = max(max_conf_diff, abs(a[5] - od[bj][5]))

    report = {
        "onnx_file": "model/weights/best.onnx",
        "onnx_size_mb": round(ONNX.stat().st_size / 1e6, 2),
        "pt_size_mb": round(PT.stat().st_size / 1e6, 2),
        "opset": 17,
        "input": {"name": inp.name, "shape": inp.shape, "dtype": "float32",
                  "color_order": "RGB", "range": "[0, 1] (piksel / 255)",
                  "resize": "letterbox: en-boy oranı korunur, 416'ya sığdırılır, ortalanır",
                  "pad_value": [114, 114, 114], "layout": "NCHW"},
        "output": {"name": outp.name, "shape": outp.shape,
                   "meaning": "her aday için [cx, cy, w, h, p_helmet, p_head] (416 piksel letterbox koordinatı)"},
        "postprocess": {"conf_threshold": CONF, "nms_iou": IOU, "nms": "sınıf bazında"},
        "class_names": {0: "helmet", 1: "head"},
        "verification": {
            "images": n_img,
            "images_with_identical_counts": n_same_counts,
            "boxes_pt": total_pt, "boxes_onnx": total_onnx,
            "boxes_matched_iou_gt_0.9": matched,
            "max_box_coordinate_diff_px": float(f"{max_coord_diff:.3g}"),
            "max_confidence_diff": float(f"{max_conf_diff:.3g}"),
        },
        "cpu_ms_per_image_incl_pre_post": {
            "onnxruntime": round(1000 * t_onnx / n_img, 1),
            "pytorch_ultralytics": round(1000 * t_pt / n_img, 1),
        },
    }
    (ROOT / "results" / "export_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
