"""Pascal VOC XML -> YOLO dönüşümü + sızıntıyı önleyen train/val/test bölmesi.

Adımlar
1. Görsel–XML çiftleri dosya adı gövdesiyle eşleştirilir; bozuk görseller ve
   okunamayan XML'ler atlanır (raporlanır).
2. Her kutu görüntü sınırlarına kırpılır, genişliği/yüksekliği < MIN_BOX_PX olanlar atılır.
3. VOC (xmin, ymin, xmax, ymax, piksel) -> YOLO (class x_center y_center w h, 0-1 normalize).
4. Sızıntı önleme: Her görselin 64-bit fark hash'i (dHash) hesaplanır. Hamming mesafesi
   <= --hash-threshold olan görseller (yakın kopya / ardışık kare) union-find ile aynı
   gruba konur. Bölme GÖRSEL değil GRUP düzeyinde yapılır; böylece aynı sahnenin
   neredeyse aynı iki karesi train ve test'e ayrı ayrı düşemez.
5. data.yaml ve split_report.json yazılır.

Kullanım:
    python dataset/scripts/convert_voc_to_yolo.py --raw dataset/raw --out dataset/yolo
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

# Sınıf eşlemesi. 'person' sınıfı bilinçli olarak dışarıda bırakılır (bkz. dokümantasyon:
# veri setinde çok az görselde ve tutarsız biçimde etiketlenmiştir).
CLASS_MAP = {"helmet": 0, "head": 1}
CLASS_NAMES = ["helmet", "head"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MIN_BOX_PX = 2.0


# ---------------------------------------------------------------- dönüşüm
def voc_box_to_yolo(xmin, ymin, xmax, ymax, w, h):
    """Piksel VOC kutusunu normalize YOLO kutusuna çevirir. Geçersizse None."""
    xmin, xmax = max(0.0, min(xmin, w)), max(0.0, min(xmax, w))
    ymin, ymax = max(0.0, min(ymin, h)), max(0.0, min(ymax, h))
    bw, bh = xmax - xmin, ymax - ymin
    if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
        return None
    return ((xmin + xmax) / 2 / w, (ymin + ymax) / 2 / h, bw / w, bh / h)


def parse_xml(path: Path):
    root = ET.parse(path).getroot()
    objs = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        objs.append(((obj.findtext("name") or "").strip(),
                     float(bb.findtext("xmin")), float(bb.findtext("ymin")),
                     float(bb.findtext("xmax")), float(bb.findtext("ymax"))))
    return objs


# ---------------------------------------------------------------- sızıntı önleme
def dhash(img: np.ndarray, size: int = 8) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def group_near_duplicates(hashes: list[int], threshold: int) -> list[int]:
    n = len(hashes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    arr = np.array(hashes, dtype=np.uint64)
    for i in range(n - 1):
        d = np.bitwise_count(arr[i + 1:] ^ arr[i])
        for j in np.nonzero(d <= threshold)[0]:
            a, b = find(i), find(i + 1 + int(j))
            if a != b:
                parent[b] = a
    return [find(i) for i in range(n)]


def split_groups(group_ids, ratios, seed):
    groups = defaultdict(list)
    for idx, g in enumerate(group_ids):
        groups[g].append(idx)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    # büyük gruplar önce: hedef oranlara daha dengeli ulaşmak için
    keys.sort(key=lambda k: -len(groups[k]))
    total = len(group_ids)
    targets = {s: r * total for s, r in ratios.items()}
    counts = {s: 0 for s in ratios}
    assign = {}
    for k in keys:
        # hedefine en uzak bölmeye ata
        s = max(ratios, key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1))
        for idx in groups[k]:
            assign[idx] = s
        counts[s] += len(groups[k])
    return assign


# ---------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--hash-threshold", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    images = {p.stem: p for p in args.raw.rglob("*") if p.suffix.lower() in IMG_EXT}
    xmls = {p.stem: p for p in args.raw.rglob("*.xml")}
    stems = sorted(set(images) & set(xmls), key=lambda s: (len(s), s))

    records, skipped = [], {"corrupt_image": [], "xml_error": [], "no_valid_object": []}
    dropped = Counter()
    for stem in stems:
        img = cv2.imread(str(images[stem]))
        if img is None:
            skipped["corrupt_image"].append(stem)
            continue
        try:
            objs = parse_xml(xmls[stem])
        except Exception:  # noqa: BLE001
            skipped["xml_error"].append(stem)
            continue
        h, w = img.shape[:2]
        lines, cls_count = [], Counter()
        for name, x1, y1, x2, y2 in objs:
            if name not in CLASS_MAP:
                dropped[f"class:{name}"] += 1
                continue
            box = voc_box_to_yolo(x1, y1, x2, y2, w, h)
            if box is None:
                dropped["degenerate_box"] += 1
                continue
            cid = CLASS_MAP[name]
            lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in box))
            cls_count[CLASS_NAMES[cid]] += 1
        if not lines:
            # helmet/head içermeyen görseller negatif örnek olarak tutulur (boş etiket)
            skipped["no_valid_object"].append(stem)
        records.append({"stem": stem, "img": images[stem], "lines": lines,
                        "hash": dhash(img), "counts": cls_count})

    group_ids = group_near_duplicates([r["hash"] for r in records], args.hash_threshold)
    ratios = dict(zip(["train", "val", "test"], args.ratios))
    assign = split_groups(group_ids, ratios, args.seed)

    if args.out.exists():
        shutil.rmtree(args.out)
    split_stats = {s: {"images": 0, "helmet": 0, "head": 0, "empty": 0} for s in ratios}
    split_members = {s: [] for s in ratios}
    for idx, r in enumerate(records):
        s = assign[idx]
        (args.out / "images" / s).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / s).mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["img"], args.out / "images" / s / r["img"].name)
        (args.out / "labels" / s / f"{r['stem']}.txt").write_text(
            "\n".join(r["lines"]) + ("\n" if r["lines"] else ""), encoding="utf-8")
        st = split_stats[s]
        st["images"] += 1
        st["helmet"] += r["counts"]["helmet"]
        st["head"] += r["counts"]["head"]
        st["empty"] += 0 if r["lines"] else 1
        split_members[s].append(r["stem"])

    # sızıntı kontrolü: hiçbir grup birden fazla bölmeye yayılmamalı
    group_splits = defaultdict(set)
    for idx, g in enumerate(group_ids):
        group_splits[g].add(assign[idx])
    leaking = sum(1 for v in group_splits.values() if len(v) > 1)
    multi = [g for g, c in Counter(group_ids).items() if c > 1]

    yaml = (f"# BaretAsist - Hard Hat Detection (YOLO formatı)\n"
            f"# 'path' bilinçli olarak yazılmaz: Ultralytics bu dosyanın klasörünü kök kabul eder,\n"
            f"# böylece proje başka bir bilgisayara taşındığında da çalışır.\n"
            f"train: images/train\nval: images/val\ntest: images/test\n\n"
            f"nc: {len(CLASS_NAMES)}\nnames:\n" +
            "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)))
    (args.out / "data.yaml").write_text(yaml, encoding="utf-8")

    report = {
        "matched_pairs": len(stems),
        "kept_images": len(records),
        "class_map": CLASS_MAP,
        "dropped_objects": dict(dropped),
        "skipped": {k: (len(v) if k != "no_valid_object" else f"{len(v)} (boş etiketle tutuldu)")
                    for k, v in skipped.items()},
        "hash_threshold": args.hash_threshold,
        "near_duplicate_groups": len(multi),
        "images_in_duplicate_groups": sum(Counter(group_ids)[g] for g in multi),
        "largest_group": max(Counter(group_ids).values()),
        "groups_spanning_multiple_splits": leaking,
        "splits": split_stats,
        "seed": args.seed,
    }
    (args.out / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (args.out / "split_members.json").write_text(json.dumps(split_members))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
