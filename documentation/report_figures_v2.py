"""Rapor için ek şekiller (2): gerçek iPhone ekranları, sistem şeması, Türkçe grafikler."""
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "documentation" / "figures"
UP = Path("/mnt/user-data/uploads")
BG = (243, 244, 246)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def shot(name, crop_bottom=False, top=0, paint=None):
    im = Image.open(UP / f"{name}-image.png").convert("RGB")
    w, h = im.size
    if paint:
        d = ImageDraw.Draw(im)
        x, y, r = paint
        d.ellipse((x - r, y - r, x + r, y + r), fill=(243, 244, 246))
    if crop_bottom:
        im = im.crop((0, 0, w, 1400))
    if top:
        im = im.crop((0, top, w, im.size[1]))
    return im


def panel(images, labels, height=1100, gap=40, label_h=110, out=None):
    ims = [i.resize((int(i.size[0] * height / i.size[1]), height)) for i in images]
    W = sum(i.size[0] for i in ims) + gap * (len(ims) - 1)
    canvas = Image.new("RGB", (W, height + label_h), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    fb, fr = ImageFont.truetype(FONT, 40), ImageFont.truetype(FONT_R, 30)
    x = 0
    for k, (im, (t1, t2)) in enumerate(zip(ims, labels)):
        canvas.paste(im, (x, label_h))
        d.rectangle((x, label_h, x + im.size[0] - 1, label_h + height - 1), outline=(200, 204, 210), width=3)
        if t1:
            d.ellipse((x, 8, x + 56, 64), fill=(242, 169, 0))
            d.text((x + 28, 36), t1, fill=(38, 49, 63), font=fb, anchor="mm")
        d.text((x + 70, 36), t2, fill=(38, 49, 63), font=fr, anchor="lm")
        x += im.size[0] + gap
    canvas.save(out, quality=90)


def phone_figures():
    home = shot("0156cb63", crop_bottom=True)
    conn = shot("b9f7f928", crop_bottom=True)
    pick = shot("56bcc644", paint=(975, 105, 62))
    res = shot("5dc00851", crop_bottom=True)
    panel([home, conn, pick, res],
          [("1", "Ana ekran"), ("2", "Bağlantı testi"), ("3", "Görsel seçme"), ("4", "Sonuç")],
          out=OUT / "kullanim_akisi.jpg")
    crowd = shot("35ab0213", crop_bottom=True)
    check = shot("cb0f34d1", top=168)
    panel([crowd, check], [("", "Kalabalık şantiye: 12 kişi"), ("", "Yakın plan: 6 kişi, 1 kontrol edin")],
          height=1100, out=OUT / "gercek_sonuclar.jpg")


def box(ax, x, y, w, h, text, fc, ec="#26313F", fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal",
            color="#111827", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, text=None, dy=0.12):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#26313F"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", va="center", fontsize=8.5, color="#374151",
                bbox=dict(fc="white", ec="none", pad=1.5))


def system_diagram():
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    # telefon
    ax.add_patch(FancyBboxPatch((0.15, 0.3), 3.1, 4.8, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#F9FAFB", ec="#9CA3AF", lw=1.2, ls="--"))
    ax.text(1.7, 4.85, "Telefon (iPhone / Android)", ha="center", fontsize=10, weight="bold", color="#26313F")
    box(ax, 0.4, 3.75, 2.6, 0.8, "Kamera / Galeri\n(expo-image-picker)", "#FFF6DB")
    box(ax, 0.4, 2.45, 2.6, 0.8, "BaretAsist uygulaması\n(React Native + Expo)", "#FFF6DB", bold=True)
    box(ax, 0.4, 0.55, 2.6, 1.25, "Bu cihazda modu\nONNX Runtime Web\nbest.onnx · letterbox 416\nNMS · sayım", "#E8F5EC")
    arrow(ax, 1.7, 3.75, 1.7, 3.25)
    arrow(ax, 1.2, 2.45, 1.2, 1.8, "görsel", dy=0.0)
    arrow(ax, 2.2, 1.8, 2.2, 2.45, "sonuç", dy=0.0)
    # sunucu
    ax.add_patch(FancyBboxPatch((4.6, 0.3), 3.6, 4.8, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#F9FAFB", ec="#9CA3AF", lw=1.2, ls="--"))
    ax.text(6.4, 4.85, "Sunucu (bilgisayar, Python)", ha="center", fontsize=10, weight="bold", color="#26313F")
    box(ax, 4.85, 3.75, 3.1, 0.8, "FastAPI + Uvicorn\n/app · /health · /predict", "#E5EDF7", bold=True)
    box(ax, 4.85, 2.45, 3.1, 0.8, "Ön işleme: BGR→RGB\nletterbox 416 · /255", "#E5EDF7")
    box(ax, 4.85, 1.35, 3.1, 0.7, "YOLOv8n (v2) · best.pt", "#E5EDF7", bold=True)
    box(ax, 4.85, 0.45, 3.1, 0.7, "NMS · sayım · uyum oranı\nkutuların çizimi", "#E5EDF7")
    arrow(ax, 6.4, 3.75, 6.4, 3.25)
    arrow(ax, 6.4, 2.45, 6.4, 2.05)
    arrow(ax, 6.4, 1.35, 6.4, 1.15)
    # bağlantı
    arrow(ax, 3.0, 3.05, 4.85, 4.0, "POST /predict\n(fotoğraf)", dy=0.0)
    arrow(ax, 4.85, 0.8, 3.0, 2.6, "JSON +\nkutulu görsel", dy=0.0)
    ax.text(3.92, 4.6, "Sunucuda modu\naynı Wi-Fi / erişim noktası", ha="center", fontsize=8, color="#6B7280", style="italic")
    # sonuç
    box(ax, 8.65, 1.6, 2.2, 2.4, "Telefondaki sonuç ekranı\n\nyeşil kutu: baretli\nkırmızı kutu: baretsiz\nturuncu kutu: kontrol edin\n\nkişi sayıları · uyum oranı\ngüvenlik durumu · süre", "#FDECEC")
    ax.text(9.75, 1.2, "İki modda da aynı\nsonuç biçimi ve ekranı", ha="center", fontsize=8, color="#6B7280", style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "sistem_semasi.png", dpi=170)
    plt.close(fig)


def training_curves(csv_path, out, title):
    rows = list(csv.DictReader(open(csv_path)))
    e = [int(r["epoch"]) for r in rows]
    g = lambda k: [float(r[k]) for r in rows]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6))
    pairs = [("train/box_loss", "val/box_loss", "Kutu kaybı (CIoU)"), ("train/cls_loss", "val/cls_loss", "Sınıf kaybı (BCE)"),
             ("train/dfl_loss", "val/dfl_loss", "Dağılım kaybı (DFL)")]
    for k, (a, b, t) in enumerate(pairs):
        ax[0, k].plot(e, g(a), "o-", c="#26313F", label="eğitim")
        ax[0, k].plot(e, g(b), "s--", c="#F2A900", label="doğrulama")
        ax[0, k].set_title(t)
        ax[0, k].set_xlabel("epoch")
        ax[0, k].legend(frameon=False)
    ax[1, 0].plot(e, g("metrics/precision(B)"), "o-", c="#2E9E4B", label="precision")
    ax[1, 0].plot(e, g("metrics/recall(B)"), "s-", c="#DC2828", label="recall")
    ax[1, 0].set_title("Doğrulama precision / recall")
    ax[1, 0].legend(frameon=False)
    ax[1, 1].plot(e, g("metrics/mAP50(B)"), "o-", c="#26313F")
    ax[1, 1].set_title("Doğrulama mAP50")
    ax[1, 2].plot(e, g("metrics/mAP50-95(B)"), "o-", c="#26313F")
    ax[1, 2].set_title("Doğrulama mAP50-95")
    for a in ax[1]:
        a.set_xlabel("epoch")
    for a in ax.ravel():
        a.set_xticks(e if len(e) <= 12 else e[::2])
        a.grid(alpha=0.25)
    fig.suptitle(title, fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def pr_curve():
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "model" / "weights" / "best.pt")).val(
        data=str(ROOT / "dataset" / "yolo" / "data.yaml"), split="test", imgsz=416, batch=16, device="cpu",
        plots=False, verbose=False, project="/tmp/prval", name="v", exist_ok=True)
    x, y = m.box.px, m.box.prec_values  # y: [sınıf, nokta]
    ap = m.box.ap50
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    names = {0: ("baretli (helmet)", "#2E9E4B"), 1: ("baretsiz (head)", "#DC2828")}
    for i, c in enumerate(m.box.ap_class_index):
        n, col = names[int(c)]
        ax.plot(x, y[i], c=col, lw=1.6, label=f"{n}  AP50 = {ap[i]:.3f}".replace(".", ","))
    ax.plot(x, y.mean(0), c="#26313F", lw=2.4, label=f"tüm sınıflar  mAP50 = {ap.mean():.3f}".replace(".", ","))
    ax.set_xlabel("Recall (duyarlılık)")
    ax.set_ylabel("Precision (kesinlik)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "pr_egrisi_tr.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    phone_figures()
    system_diagram()
    training_curves(ROOT / "results" / "egitim_kayitlari.csv", OUT / "egitim_egrileri_tr.png",
                    "Model v1: COCO ağırlıklarından transfer öğrenme (12 epoch)")
    training_curves(ROOT / "results" / "egitim_kayitlari_v2.csv", OUT / "egitim_egrileri_v2_tr.png",
                    "Model v2: ek veriyle ince ayar (6 epoch, birleşik doğrulama kümesi)")
    pr_curve()
    print("ok")
