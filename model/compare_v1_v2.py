"""Model v1 (yalnızca Hard Hat Workers) ile v2 (ek veriyle ince ayar) karşılaştırması.

İki test kümesi:
  test_v1   : v1 test kümesi (750 şantiye görseli) – v2 bu kümede gerilememeli
  test_yeni : ek veri setinden ayrılmış 1.031 görsel (yakın plan baretsiz kişiler, sınıf, şantiye)
              – v1'in zayıf olduğu dağılım

Her model ve küme için: Precision, Recall, mAP50, mAP50-95 (sınıf bazında), uygulama eşiğinde
(güven ≥ 0,35) baretsiz recall, baretsiz→baretli karışma oranı, "güvenli" denip gerçekte
baretsiz kişi bulunan görsel oranı (kontrol edin bandı olmadan ve 0,55 bandıyla).

Çıktılar: results/v1_v2_comparison.json, results/v1_v2_karsilastirma.png,
          results/v1_v2_ornekler.jpg (yakın plan test görsellerinde v1 ve v2 yan yana)
Kullanım:  python model/compare_v1_v2.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from evaluate import match, read_gt  # noqa: E402

D = ROOT / "dataset" / "yolo_v2"
SETS = {"test_v1": D / "data.yaml", "test_yeni": D / "data_test_yeni.yaml"}
MODELS = {"v1": ROOT / "model" / "weights" / "best_v1.pt", "v2": ROOT / "model" / "weights" / "best.pt"}  # best.pt = v2
NAMES = ["helmet", "head"]
BAND = 0.55
COLORS = {0: (60, 180, 75), 1: (40, 40, 220)}


def predict(model, img):
    r = model.predict(img, imgsz=416, conf=0.35, device="cpu", verbose=False)[0]
    return [(int(c), *xy, float(cf)) for xy, cf, c in zip(r.boxes.xyxy.numpy().tolist(),
                                                       r.boxes.conf.numpy(), r.boxes.cls.numpy())]


def evaluate(model, split, yaml):
    m = model.val(data=str(yaml), split="test", imgsz=416, batch=16, device="cpu", plots=False, verbose=False,
                  project=str(ROOT / "results"), name="_tmp_val", exist_ok=True)
    b = m.box
    res = {"overall": {"precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
                       "mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4)}, "per_class": {}}
    for i, c in enumerate(b.ap_class_index):
        res["per_class"][NAMES[int(c)]] = {"precision": round(float(b.p[i]), 4), "recall": round(float(b.r[i]), 4),
                                           "mAP50": round(float(b.ap50[i]), 4)}
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    safe = {"no_band": [0, 0], "band": [0, 0]}  # [güvenli denen, bunlardan gerçekte baretsiz olan]
    for p in sorted((D / "images" / split).iterdir()):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = read_gt(D / "labels" / split / f"{p.stem}.txt", w, h)
        pred = predict(model, img)
        match(gt, pred, cm=cm)
        gt_head = any(g[0] == 1 for g in gt)
        has_head = any(d[0] == 1 for d in pred)
        has_helmet = any(d[0] == 0 for d in pred)
        unsure = any(d[0] == 0 and d[5] < BAND for d in pred)
        if not has_head and has_helmet:
            safe["no_band"][0] += 1
            safe["no_band"][1] += gt_head
            if not unsure:
                safe["band"][0] += 1
                safe["band"][1] += gt_head
    heads = cm[0][1] + cm[1][1] + cm[2][1]
    res["at_conf_0.35"] = {
        "head_recall": round(cm[1][1] / heads, 4),
        "head_to_helmet_rate": round(cm[0][1] / heads, 4),
        "helmet_recall": round(cm[0][0] / max(1, cm[0][0] + cm[1][0] + cm[2][0]), 4),
        "confusion_matrix_pred_rows_true_cols": cm,
        "false_safe_images_no_band": f"{safe['no_band'][1]}/{safe['no_band'][0]}",
        "false_safe_images_band_0.55": f"{safe['band'][1]}/{safe['band'][0]}",
    }
    return res


def side_by_side(models, n=6):
    """Yakın plan (bPartB) test görsellerinde v1'in baretli dediği baretsiz kişiler: v1 ve v2 yan yana."""
    cands = []
    for p in sorted((D / "images" / "test_yeni").glob("ek_bPartB_*")):
        img = cv2.imread(str(p))
        p1 = predict(models["v1"], img)
        wrong = sum(1 for d in p1 if d[0] == 0)  # bPartB'de baret yok: her baretli tespit hatalı
        if wrong:
            cands.append((wrong, p, img, p1))
    cands.sort(key=lambda c: -c[0])
    rows = []
    for _, p, img, p1 in cands[:n]:
        p2 = predict(models["v2"], img)
        tiles = []
        for name, preds in (("v1", p1), ("v2", p2)):
            t = img.copy()
            for c, x1, y1, x2, y2, s in preds:
                cv2.rectangle(t, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[c], 3)
            t = cv2.resize(t, (360, 360))
            nh, nb = sum(d[0] == 0 for d in preds), sum(d[0] == 1 for d in preds)
            cv2.rectangle(t, (0, 0), (360, 26), (30, 30, 30), -1)
            cv2.putText(t, f"{name}: baretli={nh} baretsiz={nb}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    if rows:
        grid = [np.hstack(rows[i:i + 2]) if i + 1 < len(rows) else np.hstack([rows[i], np.zeros_like(rows[i])])
                for i in range(0, len(rows), 2)]
        cv2.imwrite(str(ROOT / "results" / "v1_v2_ornekler.jpg"), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return len(cands)


def main():
    models = {k: YOLO(str(v)) for k, v in MODELS.items()}
    out = {k: {s: evaluate(models[k], s, y) for s, y in SETS.items()} for k in MODELS}
    shutil.rmtree(ROOT / "results" / "_tmp_val", ignore_errors=True)
    out["v1_images_with_false_helmet_in_closeup_test"] = side_by_side(models)
    (ROOT / "results" / "v1_v2_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=140)
    labels = ["mAP50", "mAP50-95", "Baretsiz\nrecall", "Baretli\nrecall", "Baretsiz→baretli\nkarışma"]
    for ax, s, title in zip(axes, SETS, ["Eski test kümesi (750 şantiye görseli)",
                                         "Yeni test kümesi (1.031 görsel: yakın plan, sınıf, şantiye)"]):
        xs = np.arange(len(labels))
        for k, (name, col) in enumerate((("v1", "#9aa5b1"), ("v2", "#f2a900"))):
            r = out[name][s]
            vals = [r["overall"]["mAP50"], r["overall"]["mAP50-95"], r["at_conf_0.35"]["head_recall"],
                    r["at_conf_0.35"]["helmet_recall"], r["at_conf_0.35"]["head_to_helmet_rate"]]
            bars = ax.bar(xs + (k - 0.5) * 0.38, vals, 0.38, color=col, label=f"Model {name}")
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_xticks(xs, labels, fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Değer")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Model v1 ve v2 (ek veriyle ince ayar) – iki test kümesinde", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "v1_v2_karsilastirma.png")
    for k in MODELS:
        for s in SETS:
            print(k, s, out[k][s]["overall"], out[k][s]["at_conf_0.35"])


if __name__ == "__main__":
    main()
