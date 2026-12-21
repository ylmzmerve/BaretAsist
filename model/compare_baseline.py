"""Temel yöntem (YOLOv8n, ön-eğitimsiz, sıfırdan) ile önerilen yöntemi (YOLOv8n, COCO transfer
öğrenme) TEST kümesinde aynı koşullarda karşılaştırır.

İki model de aynı veri, aynı artırmalar, aynı epoch (12), aynı görüntü boyutu (416) ve aynı
batch (16) ile eğitildi; tek fark başlangıç ağırlıklarıdır.

Çıktılar: results/baseline_comparison.json, results/baseline_karsilastirma.png
Kullanım:  python model/compare_baseline.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from evaluate import match, read_gt  # noqa: E402

DATA = ROOT / "dataset" / "yolo" / "data.yaml"
MODELS = {
    "Temel: sıfırdan": (ROOT / "model" / "weights" / "baseline_scratch.pt", ROOT / "model" / "runs" / "baseline_scratch_yolov8n"),
    # transfer öğrenmenin etkisi v1 eğitimiyle ölçülür (aynı veri, aynı epoch); v2 için bkz. compare_v1_v2.py
    "Önerilen: transfer": (ROOT / "model" / "weights" / "best_v1.pt", ROOT / "model" / "runs" / "baret_yolov8n"),
}
NAMES = ["helmet", "head"]


def evaluate(weights: Path) -> dict:
    model = YOLO(str(weights))
    m = model.val(data=str(DATA), split="test", imgsz=416, batch=16, device="cpu",
                  plots=False, verbose=False, project=str(ROOT / "results"), name="_tmp_val", exist_ok=True)
    b = m.box
    res = {"overall": {"precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
                       "mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4)},
           "per_class": {}}
    for i, c in enumerate(b.ap_class_index):
        res["per_class"][NAMES[int(c)]] = {"precision": round(float(b.p[i]), 4), "recall": round(float(b.r[i]), 4),
                                           "mAP50": round(float(b.ap50[i]), 4), "mAP50-95": round(float(b.ap[i]), 4)}
    # uygulama eşiğinde (0.35) baretsiz recall ve baretsiz→baretli karışma
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    test_dir = DATA.parent / "images" / "test"
    for p in sorted(test_dir.iterdir()):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = read_gt(DATA.parent / "labels" / "test" / f"{p.stem}.txt", w, h)
        r = model.predict(img, imgsz=416, conf=0.35, device="cpu", verbose=False)[0]
        pred = [(int(c), *xy, float(cf)) for xy, cf, c in zip(r.boxes.xyxy.numpy().tolist(),
                                                           r.boxes.conf.numpy(), r.boxes.cls.numpy())]
        match(gt, pred, cm=cm)
    heads = cm[0][1] + cm[1][1] + cm[2][1]
    res["at_conf_0.35"] = {
        "head_recall": round(cm[1][1] / heads, 4),
        "head_to_helmet_rate": round(cm[0][1] / heads, 4),
        "helmet_recall": round(cm[0][0] / (cm[0][0] + cm[1][0] + cm[2][0]), 4),
        "confusion_matrix_pred_rows_true_cols": cm,
    }
    return res


def curve(run_dir: Path):
    rows = list(csv.DictReader(open(run_dir / "results.csv")))
    return ([int(r["epoch"]) for r in rows], [float(r["metrics/mAP50(B)"]) for r in rows],
            [float(r["val/box_loss"]) for r in rows], [float(r["train/box_loss"]) for r in rows],
            float(rows[-1]["time"]))


def main():
    out = {}
    for name, (w, run) in MODELS.items():
        out[name] = evaluate(w)
        ep, m50, vbox, tbox, t = curve(run)
        out[name]["train_time_min"] = round(t / 60, 1)
        out[name]["val_mAP50_per_epoch"] = m50
        print(name, out[name]["overall"], out[name]["at_conf_0.35"]["head_recall"])
    import shutil
    shutil.rmtree(ROOT / "results" / "_tmp_val", ignore_errors=True)
    (ROOT / "results" / "baseline_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=140)
    cols = {"Temel: sıfırdan": "#9aa5b1", "Önerilen: transfer": "#f2a900"}
    for name, (w, run) in MODELS.items():
        ep, m50, *_ = curve(run)
        a1.plot(ep, m50, marker="o", color=cols[name], label=name, lw=2)
    a1.set_title("Doğrulama mAP50 – epoch'a göre", fontsize=11)
    a1.set_xlabel("Epoch")
    a1.set_ylabel("mAP50 (doğrulama)")
    a1.set_ylim(0, 1)
    a1.grid(alpha=0.3)
    a1.legend()
    metrics = ["precision", "recall", "mAP50", "mAP50-95"]
    xs = np.arange(len(metrics) + 1)
    for k, name in enumerate(MODELS):
        vals = [out[name]["overall"][m] for m in metrics] + [out[name]["at_conf_0.35"]["head_recall"]]
        bars = a2.bar(xs + (k - 0.5) * 0.38, vals, 0.38, color=cols[name], label=name)
        for bar, v in zip(bars, vals):
            a2.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
    a2.set_xticks(xs, ["Precision", "Recall", "mAP50", "mAP50-95", "Baretsiz recall\n(güven≥0.35)"], fontsize=8.5)
    a2.set_ylim(0, 1.08)
    a2.set_ylabel("Değer (test kümesi)")
    a2.set_title("Test kümesi metrikleri (750 görsel)", fontsize=11)
    a2.legend(fontsize=8, loc="upper right")
    fig.suptitle("Temel yöntem (sıfırdan) ve önerilen yöntem (COCO transfer öğrenme) – aynı veri, 12 epoch, 416 px", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "baseline_karsilastirma.png")


if __name__ == "__main__":
    main()
