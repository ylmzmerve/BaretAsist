"""Test skorları için bootstrap güven aralığı (%95).

Son model (v2) iki test kümesinde bir kez çalıştırılır; Ultralytics doğrulayıcısının her görsel
için ürettiği eşleşme istatistikleri (tp, güven, sınıf, gerçek sınıflar) saklanır. Görseller
yerine koyarak 1.000 kez yeniden örneklenir ve her örneklemde mAP, Ultralytics'in kendi
ap_per_class fonksiyonuyla yeniden hesaplanır. Model yeniden çalıştırılmaz.
"""
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.utils import metrics as M

ROOT = Path(__file__).resolve().parents[1]
B, SEED = 1000, 42
SETS = {"test_v1": (ROOT / "dataset/yolo/data.yaml", "test"),
        "test_yeni": (ROOT / "dataset/yolo_v2/data_test_yeni.yaml", "test")}

captured = []
_orig = M.DetMetrics.update_stats


def _capture(self, stat):
    captured.append({k: np.copy(stat[k]) for k in ("tp", "conf", "pred_cls", "target_cls")})
    return _orig(self, stat)


M.DetMetrics.update_stats = _capture


def scores(items):
    tp = np.concatenate([s["tp"] for s in items], 0)
    conf = np.concatenate([s["conf"] for s in items])
    pc = np.concatenate([s["pred_cls"] for s in items])
    tc = np.concatenate([s["target_cls"] for s in items])
    res = M.ap_per_class(tp, conf, pc, tc, plot=False)
    ap, ucls = res[5], res[6]
    out = {"mAP50": float(ap[:, 0].mean()), "mAP50-95": float(ap.mean())}
    for c, a in zip(ucls, ap):
        out[f"AP50_{['helmet', 'head'][int(c)]}"] = float(a[0])
    return out


def main():
    model = YOLO(str(ROOT / "model/weights/best.pt"))
    report = {"model": "v2 (best.pt)", "bootstrap": B, "seed": SEED, "level": 0.95, "sets": {}}
    rng = np.random.default_rng(SEED)
    for name, (data, split) in SETS.items():
        captured.clear()
        m = model.val(data=str(data), split=split, imgsz=416, batch=16, device="cpu", plots=False,
                      verbose=False, project="/tmp/boot", name=name, exist_ok=True)
        items = list(captured)
        point = scores(items)
        n = len(items)
        boots = {k: [] for k in point}
        for _ in range(B):
            idx = rng.integers(0, n, n)
            s = scores([items[i] for i in idx])
            for k in boots:
                boots[k].append(s.get(k, np.nan))
        report["sets"][name] = {
            "n_images": n,
            "ultralytics_val": {"mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4)},
            "point": {k: round(v, 4) for k, v in point.items()},
            "ci95": {k: [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
                     for k, v in boots.items()},
        }
        print(name, json.dumps(report["sets"][name]), flush=True)
    (ROOT / "results/bootstrap_ci.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
