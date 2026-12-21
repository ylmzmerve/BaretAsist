"""Model v2 için ek veri: HardHat-Vest Dataset v3 (Kaggle muhammetzahitaydn/hardhat-vest-dataset-v3, CC0).

Neden? Model v1 yalnızca şantiye fotoğraflarıyla (Hard Hat Workers) eğitildi. Gerçek iPhone denemesinde
yakın plan, iç mekân, baretsiz kişilerde (selfie) yanıldı. Ek veri, özellikle SCUT-HEAD kaynaklı
yakın/orta plan baretsiz kişileri (sınıf, ofis, kalabalık) içerir.

Ek veri setinin gerçek yapısı (incelendi):
  images/{train,val,test}/*.jpg, labels/{train,val,test}/*.txt (YOLO), 640×640
  sınıflar: 0 = baret (bareti ve yüzü kapsayan kutu, bizim 'helmet' ile aynı tanım), 1 = yelek, 2 = baş
  kaynaklar dosya adından: N.jpg (SHWD/Xie), aN, bN, bpartN_N, pos_N (şantiye),
  bPartA_N (SCUT-HEAD sınıf gözetim kamerası), bPartB_N (SCUT-HEAD web, yakın/orta plan),
  hard_hat_workersN (v1 veri setimizle AYNI kaynak)

Kararlar:
  - hard_hat_workers* görsellerinin TAMAMI çıkarılır (v1 test kümesine sızıntıyı önlemek için).
  - Kalan aday görsellerden v1 doğrulama/test görselleriyle yakın kopya olanlar (dHash, Hamming ≤ 6) çıkarılır.
  - Sınıf eşlemesi: 0 → helmet (0), 2 → head (1); yelek (1) atılır.
  - Alt küme: bPartB tamamı, bPartA'dan 600, şantiye kaynaklarından 2.400 (rastgele, tohum 42).
  - Yakın kopyalar gruplanır; gruplar %70 eğitim / %10 doğrulama / %20 yeni test olarak bölünür.
  - v2 eğitim = v1 eğitim + yeni eğitim; v2 doğrulama = v1 doğrulama + yeni doğrulama.
    Test kümeleri ayrı tutulur: test_v1 (v1 test kümesi, değişmeden) ve test_yeni (ek veriden).

Kullanım:
  python dataset/scripts/build_v2_dataset.py --zip /yol/hardhat-vest-dataset-v3.zip
Çıktı: dataset/yolo_v2/{images,labels}/{train,val,test_v1,test_yeni}, data.yaml, data_test_yeni.yaml,
       build_report.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dataset" / "scripts"))
from convert_voc_to_yolo import dhash, group_near_duplicates, split_groups  # noqa: E402

V1 = ROOT / "dataset" / "yolo"
OUT = ROOT / "dataset" / "yolo_v2"
QUOTA = {"bPartB_N": None, "bPartA_N": 600, "worksite": 2400}  # None = tamamı
WORKSITE = {"N", "aN", "bN", "bpartN_N", "pos_N"}
CLASS_MAP = {"0": "0", "2": "1"}  # baret → helmet, baş → head; yelek atılır
THR = 6


def source(stem: str) -> str:
    return re.sub(r"\d+", "N", stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    z = zipfile.ZipFile(args.zip)
    names = z.namelist()
    labels = {Path(n).stem: n for n in names if n.startswith("labels/") and n.endswith(".txt")}
    images = {Path(n).stem: n for n in names if n.startswith("images/") and n.lower().endswith((".jpg", ".png"))}

    by_src = defaultdict(list)
    for stem in sorted(set(images) & set(labels)):
        by_src[source(stem)].append(stem)
    rng = random.Random(args.seed)
    pool, excluded = [], Counter()
    excluded["hard_hat_workers (v1 ile aynı kaynak)"] = len(by_src.get("hard_hat_workersN", []))
    pool += by_src.get("bPartB_N", [])
    bpa = by_src.get("bPartA_N", [])
    pool += rng.sample(bpa, min(QUOTA["bPartA_N"], len(bpa)))
    ws = [s for k in WORKSITE for s in by_src.get(k, [])]
    pool += rng.sample(sorted(ws), min(QUOTA["worksite"], len(ws)))

    # v1 doğrulama + test görsellerinin parmak izleri
    v1_hashes = np.array([dhash(cv2.imread(str(p))) for sp in ("val", "test")
                          for p in sorted((V1 / "images" / sp).iterdir())], dtype=np.uint64)

    records = []
    for stem in pool:
        data = np.frombuffer(z.read(images[stem]), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            excluded["bozuk görsel"] += 1
            continue
        h = dhash(img)
        if int(np.bitwise_count(v1_hashes ^ np.uint64(h)).min()) <= THR:
            excluded["v1 doğrulama/test ile yakın kopya"] += 1
            continue
        lines, cnt = [], Counter()
        for ln in z.read(labels[stem]).decode().split("\n"):
            parts = ln.split()
            if len(parts) == 5 and parts[0] in CLASS_MAP:
                vals = [min(1.0, max(0.0, float(v))) for v in parts[1:]]
                if vals[2] * img.shape[1] < 2 or vals[3] * img.shape[0] < 2:
                    continue
                lines.append(CLASS_MAP[parts[0]] + " " + " ".join(f"{v:.6f}" for v in vals))
                cnt["helmet" if parts[0] == "0" else "head"] += 1
        if not lines:
            excluded["baret/baş etiketi yok (yalnızca yelek)"] += 1
            continue
        records.append({"stem": stem, "src": source(stem), "hash": h, "lines": lines, "counts": cnt,
                        "ext": Path(images[stem]).suffix})

    groups = group_near_duplicates([r["hash"] for r in records], THR)
    assign = split_groups(groups, {"train": 0.7, "val": 0.1, "test_yeni": 0.2}, args.seed)

    if OUT.exists():
        shutil.rmtree(OUT)
    for sp in ("train", "val", "test_v1", "test_yeni"):
        (OUT / "images" / sp).mkdir(parents=True)
        (OUT / "labels" / sp).mkdir(parents=True)
    # v1 verisi: eğitim → train, doğrulama → val, test → test_v1 (değişmeden)
    for src_sp, dst_sp in (("train", "train"), ("val", "val"), ("test", "test_v1")):
        for p in (V1 / "images" / src_sp).iterdir():
            shutil.copy2(p, OUT / "images" / dst_sp / p.name)
            shutil.copy2(V1 / "labels" / src_sp / f"{p.stem}.txt", OUT / "labels" / dst_sp / f"{p.stem}.txt")
    stats = defaultdict(lambda: Counter())
    for i, r in enumerate(records):
        sp = assign[i]
        name = f"ek_{r['stem']}"
        (OUT / "images" / sp / f"{name}{r['ext']}").write_bytes(z.read(images[r["stem"]]))
        (OUT / "labels" / sp / f"{name}.txt").write_text("\n".join(r["lines"]) + "\n")
        stats[sp]["images"] += 1
        stats[sp][f"src:{r['src']}"] += 1
        stats[sp].update(r["counts"])

    gs = defaultdict(set)
    for i, g in enumerate(groups):
        gs[g].add(assign[i])
    common = ("# BaretAsist v2 – Hard Hat Workers (v1) + HardHat-Vest v3 alt kümesi (CC0)\n"
              "# 'path' yazılmaz: Ultralytics bu dosyanın klasörünü kök kabul eder.\n"
              "train: images/train\nval: images/val\n")
    names_yaml = "\nnc: 2\nnames:\n  0: helmet\n  1: head\n"
    (OUT / "data.yaml").write_text(common + "test: images/test_v1\n" + names_yaml)
    (OUT / "data_test_yeni.yaml").write_text(common + "test: images/test_yeni\n" + names_yaml)
    report = {
        "source_dataset": "muhammetzahitaydn/hardhat-vest-dataset-v3 (Kaggle, CC0: Public Domain)",
        "pool_selected": len(pool),
        "kept_new_images": len(records),
        "excluded": dict(excluded),
        "near_duplicate_groups_in_new": sum(1 for g, c in Counter(groups).items() if c > 1),
        "groups_spanning_multiple_splits": sum(1 for v in gs.values() if len(v) > 1),
        "new_data_by_split": {sp: dict(c) for sp, c in stats.items()},
        "v2_totals": {sp: len(list((OUT / "images" / sp).iterdir())) for sp in ("train", "val", "test_v1", "test_yeni")},
        "seed": args.seed,
    }
    (OUT / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
