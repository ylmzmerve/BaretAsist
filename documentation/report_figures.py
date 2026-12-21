"""Rapor için ek şekiller ve ölçümler (documentation/figures/ altına yazar).

1. ornek_etiketler.jpg  : her sınıftan örnek görseller, gerçek etiket kutularıyla
2. veri_dagilimi.png    : sınıf sayıları, kutu boyutu dağılımı, görsel başına kişi sayısı
3. yakin_kopya.jpg      : aynı gruba düşen yakın kopya görsel örnekleri (dHash)
   sizinti.json         : test görsellerinin eğitimde yakın kopyası olma oranı (bizim bölme / rastgele bölme)
4. artirma_mosaic.jpg   : eğitimdeki mosaic + HSV + ölçek artırmalı bir batch (Ultralytics çıktısı)
5. histogram_denemesi.jpg: karanlık bir görselde orijinal / histogram eşitleme / CLAHE / medyan
"""
import json
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dataset" / "scripts"))
from convert_voc_to_yolo import dhash  # noqa: E402

Y = ROOT / "dataset" / "yolo"
OUT = ROOT / "documentation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
GREEN, RED = (75, 158, 46), (40, 40, 220)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def labels(split, stem):
    p = Y / "labels" / split / f"{stem}.txt"
    rows = []
    for line in p.read_text().split("\n"):
        if line.strip():
            c, x, y, w, h = line.split()
            rows.append((int(c), float(x), float(y), float(w), float(h)))
    return rows


def draw_gt(img, rows):
    H, W = img.shape[:2]
    out = img.copy()
    for c, x, y, w, h in rows:
        p1 = (int((x - w / 2) * W), int((y - h / 2) * H))
        p2 = (int((x + w / 2) * W), int((y + h / 2) * H))
        cv2.rectangle(out, p1, p2, GREEN if c == 0 else RED, 2)
    return out


def caption(img, text):
    bar = np.full((26, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def fig_examples():
    stems = {"Yalnız baretli": "hard_hat_workers1043", "Karışık": "hard_hat_workers1108",
             "Kalabalık": "hard_hat_workers4732"}
    stems["Yakın plan"] = "hard_hat_workers1422"
    tiles = []
    for name, s in stems.items():
        split = next(sp for sp in ("train", "val", "test") if (Y / "labels" / sp / f"{s}.txt").exists())
        img = cv2.imread(str(next((Y / "images" / split).glob(s + ".*"))))
        img = cv2.resize(img, (300, 300))
        r = labels(split, s)
        nh, nb = sum(c == 0 for c, *_ in r), sum(c == 1 for c, *_ in r)
        tiles.append(caption(draw_gt(img, r), f"{name}: {nh} baretli, {nb} baretsiz"))
    cv2.imwrite(str(OUT / "ornek_etiketler.jpg"), np.hstack([np.pad(t, ((0, 0), (4, 4), (0, 0)), constant_values=255) for t in tiles]),
                [cv2.IMWRITE_JPEG_QUALITY, 92])


def fig_distribution():
    sizes = {0: [], 1: []}
    per_img = []
    for split in ("train", "val", "test"):
        for p in (Y / "labels" / split).glob("*.txt"):
            r = labels(split, p.stem)
            per_img.append(len(r))
            for c, x, y, w, h in r:
                sizes[c].append(np.sqrt(w * h) * 416)
    rep = json.load(open(ROOT / "results" / "dataset_report.json"))
    cc = rep["class_object_counts"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    names = ["helmet\n(baretli)", "head\n(baretsiz)", "person\n(çıkarıldı)"]
    vals = [cc["helmet"], cc["head"], cc["person"]]
    bars = ax[0].bar(names, vals, color=["#2E9E4B", "#DC2828", "#9AA3AE"])
    for b, v in zip(bars, vals):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 300, f"{v:,}".replace(",", "."), ha="center")
    ax[0].set_title("Nesne sayısı (5.000 görsel)")
    bins = np.arange(0, 140, 5)
    ax[1].hist(sizes[0], bins, alpha=0.75, color="#2E9E4B", label="baretli")
    ax[1].hist(sizes[1], bins, alpha=0.75, color="#DC2828", label="baretsiz")
    ax[1].axvline(20, ls="--", c="k", lw=1)
    ax[1].text(21, ax[1].get_ylim()[1] * 0.9, "20 px", fontsize=9)
    ax[1].set_title("Kutu boyutu (√(g·y), piksel)")
    ax[1].legend(frameon=False)
    ax[2].hist(np.clip(per_img, 0, 30), np.arange(0, 32, 1), color="#26313F")
    ax[2].set_title("Görsel başına kişi sayısı (30+ birleşik)")
    fig.tight_layout()
    fig.savefig(OUT / "veri_dagilimi.png", dpi=160)
    plt.close(fig)
    return {"median_size_helmet": float(np.median(sizes[0])), "median_size_head": float(np.median(sizes[1]))}


def leak_and_duplicates():
    members = json.load(open(Y / "split_members.json"))
    hashes, split_of, paths = [], [], []
    for split in ("train", "val", "test"):
        for stem in members[split]:
            stem = Path(stem).stem
            p = next((Y / "images" / split).glob(stem + ".*"))
            hashes.append(dhash(cv2.imread(str(p))))
            split_of.append(split)
            paths.append(p)
    arr = np.array(hashes, dtype=np.uint64)
    split_of = np.array(split_of)

    def min_dist(test_idx, train_idx):
        tr = arr[train_idx]
        return np.array([int(np.bitwise_count(tr ^ arr[i]).min()) for i in test_idx])

    idx = np.arange(len(arr))
    ours = min_dist(idx[split_of == "test"], idx[split_of == "train"])
    rnd = np.random.default_rng(42).permutation(len(arr))
    r_train, r_test = rnd[:3500], rnd[4250:]
    random_split = min_dist(r_test, r_train)
    leak = {"threshold": 6,
            "ours_test_with_near_dup_in_train": int((ours <= 6).sum()),
            "random_test_with_near_dup_in_train": int((random_split <= 6).sum()),
            "n_test": 750}
    json.dump(leak, open(OUT / "sizinti.json", "w"), indent=2)
    # örnek yakın kopya çiftleri (tüm veri içinde, en küçük mesafeli 3 çift)
    pairs = []
    for i in range(len(arr) - 1):
        d = np.bitwise_count(arr[i + 1:] ^ arr[i])
        for j in np.nonzero(d <= 6)[0]:
            pairs.append((int(d[j]), i, i + 1 + int(j)))
    pairs.sort()
    random.Random(1).shuffle(pairs)
    chosen = sorted(pairs[:3])
    rows = []
    for d, i, j in chosen:
        a = cv2.resize(cv2.imread(str(paths[i])), (240, 240))
        b = cv2.resize(cv2.imread(str(paths[j])), (240, 240))
        pad = np.full((240, 6, 3), 255, np.uint8)
        row = caption(np.hstack([a, pad, b]), f"Hamming = {d} bit  ({split_of[i]} / {split_of[j]})")
        rows.append(np.pad(row, ((0, 0), (6, 6), (0, 0)), constant_values=255))
    cv2.imwrite(str(OUT / "yakin_kopya.jpg"), np.hstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    # mesafe histogramı
    fig, ax = plt.subplots(figsize=(6, 3))
    b = np.arange(0, 33)
    ax.hist(random_split, b, alpha=0.6, color="#DC2828", label="rastgele bölme")
    ax.hist(ours, b, alpha=0.6, color="#2E9E4B", label="grup bazlı bölme (bizim)")
    ax.axvline(6.5, ls="--", c="k", lw=1)
    ax.set_xlabel("Test görselinin eğitimdeki en yakın görsele dHash uzaklığı (bit)")
    ax.set_ylabel("görsel")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "sizinti_histogram.png", dpi=160)
    plt.close(fig)
    return leak


def fig_mosaic():
    p = ROOT / "model" / "runs" / "baret_yolov8n" / "train_batch0.jpg"
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    cv2.imwrite(str(OUT / "artirma_mosaic.jpg"), img[: h // 2, : w // 2], [cv2.IMWRITE_JPEG_QUALITY, 90])


def fig_histogram():
    rep = list(csv_rows())
    dark = min((r for r in rep if r["split"] == "train"), key=lambda r: r["brightness"])
    img = cv2.resize(cv2.imread(str(dark["path"])), (300, 300))
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    he = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    cl = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    med = cv2.medianBlur(img, 3)
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.6), gridspec_kw={"height_ratios": [3, 1.3]})
    for k, (t, im) in enumerate([("Orijinal", img), ("Histogram eşitleme (Y)", he),
                                 ("CLAHE (L, 8×8)", cl), ("Medyan 3×3", med)]):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ax[0, k].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax[0, k].set_title(f"{t}\nkontrast {g.std():.1f}")
        ax[0, k].axis("off")
        ax[1, k].hist(g.ravel(), 64, (0, 255), color="#26313F")
        ax[1, k].set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "histogram_denemesi.jpg", dpi=140)
    plt.close(fig)
    return dark["path"].name


def csv_rows():
    import csv
    for r in csv.DictReader(open(ROOT / "results" / "data_quality_per_image.csv")):
        stem = Path(r.get("file") or r.get("image") or r.get("name")).stem
        for split in ("train", "val", "test"):
            ps = list((Y / "images" / split).glob(stem + ".*"))
            if ps:
                yield {"path": ps[0], "split": split, "brightness": float(r["brightness"])}
                break


if __name__ == "__main__":
    fig_examples()
    info = fig_distribution()
    leak = leak_and_duplicates()
    fig_mosaic()
    dark = fig_histogram()
    print(json.dumps({"sizes": info, "leak": leak, "dark": dark}, ensure_ascii=False))
