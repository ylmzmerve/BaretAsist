"""Koşullara göre hata analizi (Soru 3: hatalar hangi sınıf ve koşullarda yoğunlaşıyor?).

Test kümesindeki her GERÇEK kutu şu koşullara göre gruplanır ve her grup için
doğru tespit (recall), yanlış sınıf ve kaçırma oranları hesaplanır:
  - nesne ölçeği : kutu boyutu √(g×y)  <20 / 20-40 / ≥40 piksel
  - aydınlatma   : görselin gri ortalaması  <90 karanlık / 90-170 normal / >170 parlak
  - keskinlik    : Laplace varyansı  <400 düşük / 400-1500 orta / >1500 yüksek
  - kalabalık    : görseldeki nesne sayısı  1-3 / 4-9 / ≥10
  - örtüşme      : kutu başka bir gerçek kutuyla kesişiyor mu?
  - kesik (açı/kadraj): kutu görsel kenarına değiyor mu (kısmen görünen kişi)?
Tahminler ONNX modeliyle (model/export.py ile aynı ön/son işleme) üretilir; .pt ile birebir aynıdır.

Çıktılar: results/condition_analysis.json, results/condition_analysis.png
Kullanım:  python model/condition_analysis.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from export import iou, postprocess, preprocess  # noqa: E402

YOLO_DIR = ROOT / "dataset" / "yolo"
NAMES = ["helmet", "head"]


def bucket_size(px):
    return "küçük <20px" if px < 20 else ("orta 20-40px" if px < 40 else "büyük ≥40px")


def bucket_light(b):
    return "karanlık <90" if b < 90 else ("normal" if b <= 170 else "parlak >170")


def bucket_sharp(v):
    return "düşük <400" if v < 400 else ("orta" if v <= 1500 else "yüksek >1500")


def bucket_crowd(n):
    return "1-3 kişi" if n <= 3 else ("4-9 kişi" if n <= 9 else "≥10 kişi")


GROUPS = {
    "Nesne ölçeği": ["küçük <20px", "orta 20-40px", "büyük ≥40px"],
    "Aydınlatma": ["karanlık <90", "normal", "parlak >170"],
    "Keskinlik": ["düşük <400", "orta", "yüksek >1500"],
    "Kalabalık": ["1-3 kişi", "4-9 kişi", "≥10 kişi"],
    "Örtüşme": ["tek başına", "başka kutuyla örtüşen"],
    "Kadraj": ["tam görünen", "kenarda kesik"],
}


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ROOT / "model" / "weights" / "best.onnx"), providers=["CPUExecutionProvider"])
    inp, outp = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    # stats[grup][kova][sınıf] = {"n", "correct", "wrong_class", "missed"}
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: {"n": 0, "correct": 0, "wrong_class": 0, "missed": 0})))
    for p in sorted((YOLO_DIR / "images" / "test").iterdir()):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        light = bucket_light(gray.mean())
        sharp = bucket_sharp(cv2.Laplacian(gray, cv2.CV_64F).var())
        gts = []
        for ln in (YOLO_DIR / "labels" / "test" / f"{p.stem}.txt").read_text().split("\n"):
            if ln.strip():
                c, xc, yc, bw, bh = map(float, ln.split())
                xc, yc, bw, bh = xc * w, yc * h, bw * w, bh * h
                gts.append((int(c), xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2))
        crowd = bucket_crowd(len(gts))
        x, r, dx, dy = preprocess(img)
        preds = postprocess(sess.run([outp], {inp: x})[0], r, dx, dy, w, h)

        # açgözlü eşleme (güvene göre), IoU ≥ 0.5
        outcome = ["missed"] * len(gts)
        used = set()
        for pr in sorted(preds, key=lambda d: -d[5]):
            bj, bv = -1, 0.5
            for j, g in enumerate(gts):
                if j not in used:
                    v = iou(pr[1:5], g[1:5])
                    if v >= bv:
                        bj, bv = j, v
            if bj >= 0:
                used.add(bj)
                outcome[bj] = "correct" if gts[bj][0] == pr[0] else "wrong_class"

        for j, g in enumerate(gts):
            c = NAMES[g[0]]
            size = np.sqrt((g[3] - g[1]) * (g[4] - g[2]))
            overlap = any(k != j and iou(g[1:5], o[1:5]) > 0 for k, o in enumerate(gts))
            cut = g[1] <= 1 or g[2] <= 1 or g[3] >= w - 1 or g[4] >= h - 1
            keys = {
                "Nesne ölçeği": bucket_size(size), "Aydınlatma": light, "Keskinlik": sharp,
                "Kalabalık": crowd, "Örtüşme": "başka kutuyla örtüşen" if overlap else "tek başına",
                "Kadraj": "kenarda kesik" if cut else "tam görünen",
            }
            for grp, bk in keys.items():
                for cls_key in (c, "tümü"):
                    s = stats[grp][bk][cls_key]
                    s["n"] += 1
                    s[outcome[j]] += 1

    report = {}
    for grp, buckets in GROUPS.items():
        report[grp] = {}
        for bk in buckets:
            report[grp][bk] = {}
            for cls_key in ("tümü", "helmet", "head"):
                s = stats[grp][bk][cls_key]
                n = s["n"]
                report[grp][bk][cls_key] = {
                    "n": n,
                    "recall": round(s["correct"] / n, 3) if n else None,
                    "wrong_class_rate": round(s["wrong_class"] / n, 3) if n else None,
                    "miss_rate": round(s["missed"] / n, 3) if n else None,
                }
    (ROOT / "results" / "condition_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), dpi=140)
    for ax, (grp, buckets) in zip(axes.flat, GROUPS.items()):
        xs = np.arange(len(buckets))
        for k, (cls_key, col, lab) in enumerate([("helmet", "#2e9e4b", "baretli"), ("head", "#dc2828", "baretsiz")]):
            vals = [report[grp][bk][cls_key]["recall"] or 0 for bk in buckets]
            ns = [report[grp][bk][cls_key]["n"] for bk in buckets]
            bars = ax.bar(xs + (k - 0.5) * 0.38, vals, 0.38, color=col, label=lab)
            for bar, v, n in zip(bars, vals, ns):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}\nn={n}", ha="center", fontsize=6.5)
        ax.set_xticks(xs, buckets, fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Recall (doğru tespit oranı)", fontsize=8)
        ax.set_title(grp, fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("Test kümesi: koşullara göre doğru tespit oranı (güven ≥ 0.35, IoU ≥ 0.5)", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "condition_analysis.png")
    for grp in GROUPS:
        print(grp, {bk: (v["tümü"]["n"], v["helmet"]["recall"], v["head"]["recall"]) for bk, v in report[grp].items()})


if __name__ == "__main__":
    main()
