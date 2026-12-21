""""Emin değil" bandı için eşik analizi.

Kural: güveni T'nin altında kalan BARETLİ tespitler güvenli sayılmaz, "Kontrol edin" olarak
işaretlenir. Baretsiz tespitler her güvende ihlal sayılır.

Eşik DOĞRULAMA kümesinde seçilir; TEST kümesinde yalnızca seçilen eşiğin sonucu raporlanır
(test kümesi eşik seçiminde kullanılmaz).

Ölçülenler (güven ≥ 0.35 tespitler, IoU ≥ 0.5 eşleme):
  - doğru baretli tespitlerin yüzde kaçı "kontrol edin"e düşüyor (bedel)
  - baretsiz→baretli karışmalarının yüzde kaçı yakalanıyor (kazanç)
  - boşluğa/etiketsiz yere yapılan baretli tespitlerin yüzde kaçı yakalanıyor (kazanç)
  - görsel düzeyinde: "güvenli" denen görsellerin kaçında gerçekte baretsiz kişi var (yanlış güven)

Çıktılar: results/threshold_analysis.json, results/threshold_analysis.png
Kullanım:  python model/threshold_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from export import iou, postprocess, preprocess  # noqa: E402

# v2: eşik birleşik doğrulama kümesinde (v1 doğrulama + ek veri doğrulama) seçilir;
# sonuç iki test kümesinde ayrı ayrı raporlanır.
YOLO_DIR = ROOT / "dataset" / "yolo_v2"
# Seçim kuralı (doğrulama kümesinde): doğru baretlilerin en fazla %10'u "kontrol edin"e düşsün;
# bu sınırı aşmayan eşikler içinde baretsiz→baretli karışmalarını en çok yakalayan, eşitlikte en düşük eşik.
MAX_COST = 0.10
CHOSEN = None
SWEEP = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


def collect(split, sess):
    """Her görsel için: tespitler (sınıf, güven, sonuç) ve gerçekte baretsiz var mı."""
    inp, outp = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    images = []
    for p in sorted((YOLO_DIR / "images" / split).iterdir()):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = []
        for ln in (YOLO_DIR / "labels" / split / f"{p.stem}.txt").read_text().split("\n"):
            if ln.strip():
                c, xc, yc, bw, bh = map(float, ln.split())
                gt.append((int(c), (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
        x, r, dx, dy = preprocess(img)
        preds = postprocess(sess.run([outp], {inp: x})[0], r, dx, dy, w, h)
        used, dets = set(), []
        for d in sorted(preds, key=lambda d: -d[5]):
            bj, bv = -1, 0.5
            for j, g in enumerate(gt):
                if j not in used and iou(d[1:5], g[1:5]) >= bv:
                    bj, bv = j, iou(d[1:5], g[1:5])
            if bj >= 0:
                used.add(bj)
                dets.append((d[0], d[5], "ok" if gt[bj][0] == d[0] else "wrong"))
            else:
                dets.append((d[0], d[5], "fp"))
        images.append({"dets": dets, "gt_has_head": any(g[0] == 1 for g in gt)})
    return images


def evaluate(images, t):
    hel = [d for im in images for d in im["dets"] if d[0] == 0]
    ok = [d for d in hel if d[2] == "ok"]
    wrong = [d for d in hel if d[2] == "wrong"]
    fp = [d for d in hel if d[2] == "fp"]
    frac = lambda lst: round(sum(d[1] < t for d in lst) / len(lst), 4) if lst else None
    safe = needs_check = false_safe = 0
    for im in images:
        has_head = any(d[0] == 1 for d in im["dets"])
        has_unsure = any(d[0] == 0 and d[1] < t for d in im["dets"])
        has_helmet = any(d[0] == 0 for d in im["dets"])
        if not has_head and has_unsure:
            needs_check += 1
        elif not has_head and has_helmet:
            safe += 1
            false_safe += im["gt_has_head"]
    return {
        "threshold": t,
        "correct_helmets_flagged": frac(ok), "correct_helmets_flagged_n": f"{sum(d[1] < t for d in ok)}/{len(ok)}",
        "head_to_helmet_caught": frac(wrong), "head_to_helmet_caught_n": f"{sum(d[1] < t for d in wrong)}/{len(wrong)}",
        "helmet_false_positives_caught": frac(fp), "helmet_false_positives_caught_n": f"{sum(d[1] < t for d in fp)}/{len(fp)}",
        "images_declared_safe": safe,
        "images_needs_check": needs_check,
        "false_safe_images": false_safe,
        "false_safe_rate": round(false_safe / safe, 4) if safe else None,
    }


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ROOT / "model" / "weights" / "best.onnx"), providers=["CPUExecutionProvider"])
    val, test, test_new = collect("val", sess), collect("test_v1", sess), collect("test_yeni", sess)
    val_sweep = [evaluate(val, t) for t in SWEEP]
    global CHOSEN
    allowed = [r for r in val_sweep if r["correct_helmets_flagged"] <= MAX_COST]
    best = max(allowed, key=lambda r: (r["head_to_helmet_caught"], -r["threshold"]))
    CHOSEN = best["threshold"]
    report = {
        "rule": "güven < eşik olan baretli tespitler 'Kontrol edin'; baretsiz tespitler her güvende ihlal",
        "selection_split": "val",
        "chosen_threshold": CHOSEN,
        "max_cost": MAX_COST,
        "selection_rule": ("doğrulama kümesinde doğru baretlilerin en fazla %10'u kontrole düşsün; bu sınır içinde "
                           "baretsiz→baretli karışmalarını en çok yakalayan (eşitlikte en düşük) eşik"),
        "val_sweep": val_sweep,
        "test": {"without_band": evaluate(test, 0.35), "with_band": evaluate(test, CHOSEN)},
        "test_yeni": {"without_band": evaluate(test_new, 0.35), "with_band": evaluate(test_new, CHOSEN)},
    }
    (ROOT / "results" / "threshold_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=140)
    xs = [r["threshold"] for r in val_sweep]
    ax.plot(xs, [r["correct_helmets_flagged"] for r in val_sweep], "o-", color="#9aa5b1", lw=2,
            label="Bedel: doğru baretlilerin 'kontrol edin'e düşen oranı")
    ax.plot(xs, [r["helmet_false_positives_caught"] for r in val_sweep], "o-", color="#d97706", lw=2,
            label="Kazanç: baretli yanlış pozitiflerin yakalanan oranı")
    ax.plot(xs, [r["head_to_helmet_caught"] for r in val_sweep], "o-", color="#dc2828", lw=2,
            label="Kazanç: baretsiz→baretli karışmalarının yakalanan oranı")
    ax.axvline(CHOSEN, color="#26313f", ls="--", lw=1.2)
    ax.axhline(MAX_COST, color="#9aa5b1", ls=":", lw=1)
    ax.text(SWEEP[0], MAX_COST + 0.015, "bedel sınırı %10", fontsize=8, color="#5b6573")
    ax.text(CHOSEN + 0.005, 0.03, f"seçilen eşik {CHOSEN:.2f}".replace(".", ","), fontsize=8.5, color="#26313f")
    ax.set_xlabel("Baretli tespit için onay eşiği (güven)")
    ax.set_ylabel("Oran (doğrulama kümesi)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"'Emin değil' bandı: eşik seçimi (doğrulama kümesi, {len(val)} görsel)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "threshold_analysis.png")
    print(json.dumps({"chosen": CHOSEN, "val": best, "test": report["test"], "test_yeni": report["test_yeni"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
