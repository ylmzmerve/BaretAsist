"""Eğitilmiş modeli TEST bölmesinde değerlendirir.

Üretilenler (results/ altında):
  metrics_test.json        Precision, Recall, mAP50, mAP50-95 (genel ve sınıf bazında)
                           + kişi sayımı doğruluğu (gerçek vs tahmin)
  test_val/                Ultralytics çıktıları: confusion_matrix*.png, PR eğrileri
  error_analysis/          En hatalı test görselleri: solda gerçek, sağda tahmin
  error_analysis.json      Hatalı görsellerin listesi

Kullanım:
    python model/evaluate.py --weights model/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["helmet", "head"]
COLORS = {0: (60, 180, 75), 1: (40, 40, 220)}
LABEL_TR = {0: "Baretli", 1: "Baretsiz"}


def read_gt(label_path: Path, w: int, h: int):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().split("\n"):
            if not line.strip():
                continue
            c, xc, yc, bw, bh = line.split()
            xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
            boxes.append((int(c), xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2, 1.0))
    return boxes


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(gt, pred, thr=0.5, cm=None):
    """Açgözlü eşleme. Dönen: tp, yanlış sınıf, fp, fn sayıları.
    cm verilirse karışıklık matrisini doldurur: cm[tahmin][gerçek], indeks 2 = arka plan."""
    used = set()
    tp = wrong_cls = 0
    for p in sorted(pred, key=lambda x: -x[5]):
        best_j, best_iou = -1, thr
        for j, g in enumerate(gt):
            if j in used:
                continue
            v = iou(p[1:5], g[1:5])
            if v >= best_iou:
                best_j, best_iou = j, v
        if best_j >= 0:
            used.add(best_j)
            if cm is not None:
                cm[p[0]][gt[best_j][0]] += 1
            if gt[best_j][0] == p[0]:
                tp += 1
            else:
                wrong_cls += 1
        elif cm is not None:
            cm[p[0]][2] += 1                       # boşluğa yapılan tespit (FP)
    fp = len(pred) - tp - wrong_cls
    fn = len(gt) - len(used)
    if cm is not None:
        for j, g in enumerate(gt):
            if j not in used:
                cm[2][g[0]] += 1                   # kaçırılan nesne (FN)
    return tp, wrong_cls, fp, fn


def draw(img, boxes, title):
    out = img.copy()
    for c, x1, y1, x2, y2, conf in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[c], 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (30, 30, 30), -1)
    cv2.putText(out, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def plot_cm(cm, conf, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["helmet\n(baretli)", "head\n(baretsiz)", "arka plan"]
    a = np.array(cm)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    ax.imshow(a, cmap="Blues")
    for i in range(3):
        for j in range(3):
            if i == 2 and j == 2:
                ax.text(j, i, "—", ha="center", va="center", color="#888")
                continue
            ax.text(j, i, str(a[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if a[i, j] > a.max() * 0.5 else "#1c2430")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Gerçek sınıf")
    ax.set_ylabel("Tahmin edilen sınıf")
    ax.set_title(f"Test kümesi karışıklık matrisi (güven ≥ {conf}, IoU ≥ 0.5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "model" / "weights" / "best.pt")
    ap.add_argument("--data", type=Path, default=ROOT / "dataset" / "yolo" / "data.yaml")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--conf", type=float, default=0.35, help="Sayım/hata analizi için güven eşiği")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top-errors", type=int, default=12)
    args = ap.parse_args()

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    model = YOLO(str(args.weights))

    # 1) Standart metrikler (mAP, P, R, confusion matrix) - test bölmesi
    val_dir = out_dir / "test_val"
    if val_dir.exists():
        shutil.rmtree(val_dir)
    m = model.val(data=str(args.data), split="test", imgsz=args.imgsz, device=args.device,
                  batch=16, plots=True, project=str(out_dir), name="test_val", exist_ok=True,
                  verbose=False)
    box = m.box
    per_class = {}
    for i, cid in enumerate(box.ap_class_index):
        per_class[NAMES[int(cid)]] = {
            "precision": round(float(box.p[i]), 4), "recall": round(float(box.r[i]), 4),
            "mAP50": round(float(box.ap50[i]), 4), "mAP50-95": round(float(box.ap[i]), 4),
        }
    metrics = {
        "split": "test",
        "weights": str(args.weights.relative_to(ROOT)) if args.weights.is_relative_to(ROOT) else str(args.weights),
        "imgsz": args.imgsz,
        "overall": {
            "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4), "mAP50-95": round(float(box.map), 4),
        },
        "per_class": per_class,
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
    }

    # 2) Gerçek vs tahmin karşılaştırması: kişi sayımı ve hata analizi
    data_root = args.data.parent
    test_imgs = sorted((data_root / "images" / "test").iterdir())
    rows = []
    tot = {"tp": 0, "wrong_cls": 0, "fp": 0, "fn": 0}
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for p in test_imgs:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = read_gt(data_root / "labels" / "test" / f"{p.stem}.txt", w, h)
        r = model.predict(img, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        pred = [(int(c), *xy, float(cf)) for xy, cf, c in
                zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]
        tp, wc, fp, fn = match(gt, pred, cm=cm)
        for k, v in zip(tot, (tp, wc, fp, fn)):
            tot[k] += v
        g_cnt = [sum(1 for b in gt if b[0] == c) for c in (0, 1)]
        p_cnt = [sum(1 for b in pred if b[0] == c) for c in (0, 1)]
        rows.append({"image": p.name, "gt_helmet": g_cnt[0], "gt_head": g_cnt[1],
                     "pred_helmet": p_cnt[0], "pred_head": p_cnt[1],
                     "tp": tp, "wrong_class": wc, "fp": fp, "fn": fn,
                     "errors": wc + fp + fn,
                     "gt_violation": g_cnt[1] > 0, "pred_violation": p_cnt[1] > 0})

    n = len(rows)
    abs_err = [abs(r["gt_helmet"] - r["pred_helmet"]) + abs(r["gt_head"] - r["pred_head"]) for r in rows]
    viol_tp = sum(r["gt_violation"] and r["pred_violation"] for r in rows)
    viol_fp = sum((not r["gt_violation"]) and r["pred_violation"] for r in rows)
    viol_fn = sum(r["gt_violation"] and (not r["pred_violation"]) for r in rows)
    viol_tn = n - viol_tp - viol_fp - viol_fn
    metrics["counting"] = {
        "conf_threshold": args.conf,
        "iou_match_threshold": 0.5,
        "test_images": n,
        "box_level": tot,
        "count_exact_match_rate": round(sum(e == 0 for e in abs_err) / n, 4),
        "count_mean_abs_error_per_image": round(float(np.mean(abs_err)), 3),
        "gt_total": {"helmet": sum(r["gt_helmet"] for r in rows), "head": sum(r["gt_head"] for r in rows)},
        "pred_total": {"helmet": sum(r["pred_helmet"] for r in rows), "head": sum(r["pred_head"] for r in rows)},
        "image_level_violation_detection": {
            "description": "Görselde en az bir baretsiz kişi var mı? (gerçek vs tahmin)",
            "tp": viol_tp, "fp": viol_fp, "fn": viol_fn, "tn": viol_tn,
            "precision": round(viol_tp / (viol_tp + viol_fp), 4) if viol_tp + viol_fp else None,
            "recall": round(viol_tp / (viol_tp + viol_fn), 4) if viol_tp + viol_fn else None,
            "accuracy": round((viol_tp + viol_tn) / n, 4),
        },
    }
    metrics["counting"]["confusion_matrix"] = {
        "rows_predicted_cols_true": ["helmet", "head", "background"], "matrix": cm}
    plot_cm(cm, args.conf, out_dir / "confusion_matrix_conf035.png")
    (out_dir / "metrics_test.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    # 3) En hatalı görseller: yan yana gerçek / tahmin
    err_dir = out_dir / "error_analysis"
    if err_dir.exists():
        shutil.rmtree(err_dir)
    err_dir.mkdir()
    worst = sorted(rows, key=lambda r: -r["errors"])[: args.top_errors]
    for r in worst:
        p = data_root / "images" / "test" / r["image"]
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = read_gt(data_root / "labels" / "test" / f"{p.stem}.txt", w, h)
        res = model.predict(img, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        pred = [(int(c), *xy, float(cf)) for xy, cf, c in
                zip(res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy())]
        left = draw(img, gt, f"GERCEK  baretli={r['gt_helmet']} baretsiz={r['gt_head']}")
        right = draw(img, pred, f"TAHMIN  baretli={r['pred_helmet']} baretsiz={r['pred_head']}")
        cv2.imwrite(str(err_dir / f"{p.stem}.jpg"), np.hstack([left, right]))
    (out_dir / "error_analysis.json").write_text(json.dumps(
        {"worst_images": worst, "all_images_summary": {"with_errors": sum(r["errors"] > 0 for r in rows), "total": n}},
        indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
