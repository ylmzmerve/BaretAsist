"""Görüntü kalitesi ve veri özellikleri analizi (Soru 1: elde etme koşulları ve veri kalitesi).

Her görsel için hesaplananlar:
  - kanal sayısı / PIL modu / dosya biçimi
  - parlaklık     : gri tonun ortalaması (0-255).  < 60 karanlık, > 190 aşırı parlak
  - kontrast      : gri tonun standart sapması.     < 35 düşük kontrast
  - bulanıklık    : Laplace operatörü varyansı.     < 100 bulanık (yaygın kullanılan eşik)
  - kırpılmış piksel oranı: ≤5 veya ≥250 olan piksellerin oranı (pozlama sorunu göstergesi)
  - gürültü tahmini: görüntü ile 3x3 medyan filtreli hâli arasındaki farkın standart sapması
  - renk doygunluğu: HSV S kanalının ortalaması
Etiketlerden: kutu boyutu (piksel), görsel başına nesne sayısı.

Çıktılar: results/data_quality.json, results/data_quality.png, results/data_quality_per_image.csv
Kullanım:  python dataset/scripts/quality_analysis.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
YOLO = ROOT / "dataset" / "yolo"
OUT = ROOT / "results"

DARK, BRIGHT, LOW_CONTRAST, BLURRY = 60, 190, 35, 100


def image_stats(bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    med = cv2.medianBlur(gray, 3)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "blur_laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "clipped_ratio": float(((gray <= 5) | (gray >= 250)).mean()),
        "noise_std": float((gray.astype(np.int16) - med).std()),
        "saturation": float(hsv[..., 1].mean()),
    }


def box_sizes(label: Path, w: int, h: int):
    out = []
    for ln in label.read_text().split("\n"):
        if ln.strip():
            c, _, _, bw, bh = ln.split()
            out.append((int(c), float(np.sqrt(float(bw) * w * float(bh) * h))))
    return out


def size_bucket(px: float) -> str:
    return "küçük (<20 px)" if px < 20 else ("orta (20-40 px)" if px < 40 else "büyük (≥40 px)")


def main():
    rows, modes, formats, sizes_all = [], {}, {}, {0: [], 1: []}
    for split in ("train", "val", "test"):
        for p in sorted((YOLO / "images" / split).iterdir()):
            with Image.open(p) as im:
                modes[im.mode] = modes.get(im.mode, 0) + 1
                formats[im.format] = formats.get(im.format, 0) + 1
            bgr = cv2.imread(str(p))
            h, w = bgr.shape[:2]
            s = image_stats(bgr)
            boxes = box_sizes(YOLO / "labels" / split / f"{p.stem}.txt", w, h)
            for c, px in boxes:
                sizes_all[c].append(px)
            rows.append({"image": p.name, "split": split, "width": w, "height": h,
                         "objects": len(boxes), **{k: round(v, 3) for k, v in s.items()}})

    def arr(k):
        return np.array([r[k] for r in rows])

    def pct(mask):
        return round(100 * float(mask.mean()), 2)

    def summary(a):
        return {"min": round(float(a.min()), 2), "p5": round(float(np.percentile(a, 5)), 2),
                "median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2),
                "max": round(float(a.max()), 2)}

    b, c, bl, cl = arr("brightness"), arr("contrast"), arr("blur_laplacian_var"), arr("clipped_ratio")
    report = {
        "images": len(rows),
        "file_format": formats,
        "pil_mode_channels": modes,
        "note_channels": "PNG dosyaları RGB (3 kanal, kanal başına 8 bit). Model de 3 kanallı RGB giriş alır.",
        "brightness": summary(b), "contrast": summary(c), "blur_laplacian_var": summary(bl),
        "noise_std": summary(arr("noise_std")), "saturation": summary(arr("saturation")),
        "clipped_ratio": summary(cl),
        "quality_flags_percent": {
            f"karanlık (parlaklık < {DARK})": pct(b < DARK),
            f"aşırı parlak (parlaklık > {BRIGHT})": pct(b > BRIGHT),
            f"düşük kontrast (std < {LOW_CONTRAST})": pct(c < LOW_CONTRAST),
            f"bulanık (Laplace varyansı < {BLURRY})": pct(bl < BLURRY),
            "pozlama sorunu (piksellerin >%10'u kırpılmış)": pct(cl > 0.10),
        },
        "box_size_px": {name: summary(np.array(sizes_all[i])) for i, name in enumerate(["helmet", "head"])},
        "box_size_buckets": {
            name: {bk: int(sum(size_bucket(s) == bk for s in sizes_all[i]))
                   for bk in ("küçük (<20 px)", "orta (20-40 px)", "büyük (≥40 px)")}
            for i, name in enumerate(["helmet", "head"])},
        "objects_per_image": summary(arr("objects")),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "data_quality.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with open(OUT / "data_quality_per_image.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # grafik
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), dpi=140)
    specs = [
        (ax[0, 0], b, "Parlaklık (gri ortalama, 0–255)", [(DARK, "karanlık"), (BRIGHT, "aşırı parlak")]),
        (ax[0, 1], c, "Kontrast (gri standart sapma)", [(LOW_CONTRAST, "düşük kontrast")]),
        (ax[1, 0], np.log10(bl + 1), "Keskinlik: log10(Laplace varyansı)", [(np.log10(BLURRY + 1), "bulanık eşiği")]),
    ]
    for a, data, title, lines in specs:
        a.hist(data, bins=50, color="#3b6ea8", alpha=0.85)
        for x, lab in lines:
            a.axvline(x, color="#c62828", ls="--", lw=1.2)
            a.text(x, a.get_ylim()[1] * 0.92, f" {lab}", color="#c62828", fontsize=8)
        a.set_title(title, fontsize=10)
        a.set_xlabel(title.split(" (")[0].split(":")[0])
        a.set_ylabel("Görsel sayısı")
    a = ax[1, 1]
    bins = np.linspace(0, 120, 49)
    a.hist(sizes_all[0], bins=bins, alpha=0.7, label="helmet (baretli)", color="#2e9e4b")
    a.hist(sizes_all[1], bins=bins, alpha=0.7, label="head (baretsiz)", color="#dc2828")
    a.set_title("Kutu boyutu: √(genişlik×yükseklik), piksel", fontsize=10)
    a.set_xlabel("Kutu boyutu (piksel)")
    a.set_ylabel("Nesne sayısı")
    a.legend(fontsize=8)
    fig.suptitle("Hard Hat veri seti – görüntü kalitesi ve nesne boyutu dağılımları (5000 görsel)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "data_quality.png")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
