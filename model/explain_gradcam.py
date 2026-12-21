"""Grad-CAM ile açıklanabilirlik (Soru 3: modelin hangi bölgelere baktığı).

YOLOv8 bir sınıflandırıcı değil dedektördür. Bu yüzden Grad-CAM şöyle uyarlanır:
  1. Hedef skor: Belirli bir sınıf (helmet veya head) için, NMS sonrası kalan tespitlerin
     bulunduğu aday konumlardaki sınıf olasılıklarının toplamı.
  2. Bu skorun, Detect başlığına giren üç özellik haritasına (katman 15: 52×52, 18: 26×26,
     21: 13×13) göre gradyanı alınır.
     Yalnızca hedef tespitlerin geldiği ölçeklerin haritaları kullanılır.
3. Her harita için kanal ağırlığı = gradyanın uzamsal ortalaması;
     CAM = ReLU(Σ ağırlık × aktivasyon). Üç ölçek 416×416'ya büyütülüp normalize edilerek toplanır.
Sonuç: "Model bu sınıfa karar verirken görüntünün neresine baktı?" sorusuna sınıfa özgü ısı haritası.

Otomatik seçilen örnekler (test kümesi): başarılı karışık sahne, küçük başların kaçırıldığı
kalabalık sahne, karanlık sahne ve baretsiz kişinin "baretli" sanıldığı sahne.

Çıktı: results/gradcam/*.jpg ve results/gradcam_panel.jpg
Kullanım:  python model/explain_gradcam.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from export import iou, letterbox, postprocess, preprocess  # noqa: E402

YOLO_DIR = ROOT / "dataset" / "yolo"
LAYERS = [15, 18, 21]
CONF = 0.35
COLORS = {0: (60, 180, 75), 1: (40, 40, 220)}


def read_gt(stem, w, h):
    out = []
    for ln in (YOLO_DIR / "labels" / "test" / f"{stem}.txt").read_text().split("\n"):
        if ln.strip():
            c, xc, yc, bw, bh = map(float, ln.split())
            out.append((int(c), (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
    return out


def pick_examples(sess):
    """Test kümesinden dört öğretici örnek seçer."""
    inp, outp = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    rows = []
    for p in sorted((YOLO_DIR / "images" / "test").iterdir()):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = read_gt(p.stem, w, h)
        x, r, dx, dy = preprocess(img)
        pr = postprocess(sess.run([outp], {inp: x})[0], r, dx, dy, w, h)
        used, missed_small, wrong_head = set(), 0, 0
        correct = 0
        for d in sorted(pr, key=lambda d: -d[5]):
            bj, bv = -1, 0.5
            for j, g in enumerate(gt):
                if j not in used and iou(d[1:5], g[1:5]) >= bv:
                    bj, bv = j, iou(d[1:5], g[1:5])
            if bj >= 0:
                used.add(bj)
                correct += gt[bj][0] == d[0]
                wrong_head += gt[bj][0] == 1 and d[0] == 0
        for j, g in enumerate(gt):
            if j not in used and np.sqrt((g[3] - g[1]) * (g[4] - g[2])) < 20:
                missed_small += 1
        gray = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        n_head = sum(g[0] == 1 for g in gt)
        rows.append(dict(name=p.name, n=len(gt), n_head=n_head, correct=correct, missed_small=missed_small,
                         wrong_head=wrong_head, mean_gray=gray, perfect=correct == len(gt) == len(pr)))
    chosen = []

    def take(cands, label):
        for r in cands:
            if r["name"] not in [c[0] for c in chosen]:
                chosen.append((r["name"], label))
                return

    take(sorted([r for r in rows if r["perfect"] and r["n_head"] >= 2 and r["n"] - r["n_head"] >= 2],
                key=lambda r: -r["n"]), "Başarılı: karışık sahne, tüm kişiler doğru")
    take(sorted(rows, key=lambda r: -r["missed_small"]), "Başarısız: küçük/uzak başlar kaçırıldı")
    # en karanlık (ortalama gri ton en düşük) ve baretsiz kişi içeren görsel
    take(sorted([r for r in rows if r["n_head"] >= 1], key=lambda r: r["mean_gray"]),
         "Zor koşul: karanlık sahne")
    take(sorted([r for r in rows if r["wrong_head"] > 0], key=lambda r: -r["wrong_head"]),
         "Başarısız: baretsiz kişi 'baretli' sanıldı")
    return chosen


class GradCAM:
    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(str(weights)).model.float().eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.acts = {}
        for i in LAYERS:
            self.model.model[i].register_forward_hook(self._hook(i))

    def _hook(self, i):
        def fn(_, __, out):
            if out.requires_grad:
                out.retain_grad()
            self.acts[i] = out
        return fn

    def __call__(self, x: np.ndarray, cls: int, positions: list[int]):
        t = torch.from_numpy(x).requires_grad_(True)
        out = self.model(t)
        y = out[0] if isinstance(out, (list, tuple)) else out          # (1, 6, 3549)
        if not positions:
            return np.zeros((x.shape[2], x.shape[3]), np.float32)
        score = y[0, 4 + cls, positions].sum()
        self.model.zero_grad()
        score.backward()
        cam_total = np.zeros((x.shape[2], x.shape[3]), np.float32)
        # Yalnızca hedef tespitlerin geldiği ölçek(ler) kullanılır; diğer ölçekler gürültü ekler.
        # Aday indeksleri: 0-2703 → adım 8 (katman 15), 2704-3379 → adım 16 (18), 3380+ → adım 32 (21)
        n8, n16 = (x.shape[2] // 8) * (x.shape[3] // 8), (x.shape[2] // 16) * (x.shape[3] // 16)
        used_layers = {15 if k < n8 else (18 if k < n8 + n16 else 21) for k in positions}
        for i in [li for li in LAYERS if li in used_layers]:
            a, g = self.acts[i][0], self.acts[i].grad[0]            # (C, H, W)
            w = g.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((w * a).sum(0)).detach().numpy()
            if cam.max() > 0:
                cam = cam / cam.max()
            cam_total += cv2.resize(cam, (x.shape[3], x.shape[2]), interpolation=cv2.INTER_LINEAR)
        if cam_total.max() > 0:
            cam_total /= cam_total.max()
        return cam_total


def det_positions(raw, cls, dets_lb):
    """NMS sonrası her tespitin ham çıktıdaki aday indeksini bulur (letterbox koordinatı)."""
    p = raw[0].T
    xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    pos = []
    for d in dets_lb:
        if d[0] != cls:
            continue
        cand = np.where(p[:, 4 + cls] >= CONF)[0]
        if len(cand):
            ious = [iou(d[1:5], xyxy[k]) for k in cand]
            pos.append(int(cand[int(np.argmax(ious))]))
    return pos


def overlay(img, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.55, heat, 0.45, 0)


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (30, 30, 30), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ROOT / "model" / "weights" / "best.onnx"), providers=["CPUExecutionProvider"])
    examples = pick_examples(sess)
    cammer = GradCAM(ROOT / "model" / "weights" / "best.pt")
    out_dir = ROOT / "results" / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, meta = [], []
    for name, desc in examples:
        img = cv2.imread(str(YOLO_DIR / "images" / "test" / name))
        h, w = img.shape[:2]
        x, r, dx, dy = preprocess(img)
        lb = letterbox(img)[0]
        with torch.no_grad():
            raw = cammer.model(torch.from_numpy(x))
            raw = (raw[0] if isinstance(raw, (list, tuple)) else raw).numpy()
        dets = postprocess(raw, r, dx, dy, w, h)
        # tespitleri letterbox koordinatına çevir
        dets_lb = [(c, x1 * r + dx, y1 * r + dy, x2 * r + dx, y2 * r + dy, s) for c, x1, y1, x2, y2, s in dets]
        gt = read_gt(Path(name).stem, w, h)
        gt_img = lb.copy()
        for c, x1, y1, x2, y2 in gt:
            cv2.rectangle(gt_img, (int(x1 * r + dx), int(y1 * r + dy)), (int(x2 * r + dx), int(y2 * r + dy)), COLORS[c], 2)
        pred_img = lb.copy()
        for c, x1, y1, x2, y2, s in dets_lb:
            cv2.rectangle(pred_img, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[c], 2)
        cams = []
        for cls, nm in ((0, "baretli"), (1, "baretsiz")):
            cam = cammer(x, cls, det_positions(raw, cls, dets_lb))
            cams.append(label(overlay(lb, cam), f"Grad-CAM: {nm} sinifi"))
        g_cnt = [sum(g[0] == c for g in gt) for c in (0, 1)]
        p_cnt = [sum(d[0] == c for d in dets) for c in (0, 1)]
        row = np.hstack([label(gt_img, f"GERCEK  baretli={g_cnt[0]} baretsiz={g_cnt[1]}"),
                         label(pred_img, f"TAHMIN  baretli={p_cnt[0]} baretsiz={p_cnt[1]}"), *cams])
        cv2.imwrite(str(out_dir / f"{Path(name).stem}_gradcam.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows.append(row)
        meta.append({"image": name, "case": desc, "gt": {"helmet": g_cnt[0], "head": g_cnt[1]},
                     "pred": {"helmet": p_cnt[0], "head": p_cnt[1]}})
        print(name, desc, g_cnt, p_cnt)
    cv2.imwrite(str(ROOT / "results" / "gradcam_panel.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (ROOT / "results" / "gradcam_examples.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
