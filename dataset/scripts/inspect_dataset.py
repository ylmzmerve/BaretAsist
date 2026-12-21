"""Ham Hard Hat Detection veri setini inceler ve rapor üretir.

Beklenen ham yapı (Kaggle andrewmvd/hard-hat-detection, çıkarıldıktan sonra):
    <raw>/images/*.png
    <raw>/annotations/*.xml   (Pascal VOC)
Klasör adları farklıysa script tüm alt klasörleri tarar ve görselleri XML'lerle
dosya adı gövdesi (stem) üzerinden eşleştirir.

Kullanım:
    python dataset/scripts/inspect_dataset.py --raw dataset/raw --out results/dataset_report.json
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def find_pairs(raw: Path):
    images = {p.stem: p for p in raw.rglob("*") if p.suffix.lower() in IMG_EXT}
    xmls = {p.stem: p for p in raw.rglob("*.xml")}
    return images, xmls


def parse_voc(xml_path: Path) -> dict:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    objs = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        objs.append({
            "name": (obj.findtext("name") or "").strip(),
            "difficult": int(obj.findtext("difficult", "0") or 0),
            "xmin": float(bb.findtext("xmin")), "ymin": float(bb.findtext("ymin")),
            "xmax": float(bb.findtext("xmax")), "ymax": float(bb.findtext("ymax")),
        })
    return {"filename": root.findtext("filename"), "width": w, "height": h, "objects": objs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/dataset_report.json"))
    args = ap.parse_args()

    images, xmls = find_pairs(args.raw)
    stems = sorted(set(images) & set(xmls))
    report = {
        "raw_dir": str(args.raw),
        "image_files": len(images),
        "xml_files": len(xmls),
        "matched_pairs": len(stems),
        "images_without_xml": sorted(set(images) - set(xmls))[:50],
        "xml_without_image": sorted(set(xmls) - set(images))[:50],
        "folders": sorted({str(p.parent.relative_to(args.raw)) for p in list(images.values()) + list(xmls.values())}),
    }

    class_counts, images_per_class = Counter(), Counter()
    size_counts, objs_per_image = Counter(), []
    corrupt, xml_errors, size_mismatch, invalid_boxes, out_of_bounds, empty = [], [], [], [], [], []
    filename_field_mismatch = 0
    example_xml = None

    for i, stem in enumerate(stems):
        try:
            ann = parse_voc(xmls[stem])
        except Exception as exc:  # noqa: BLE001
            xml_errors.append({"file": stem, "error": str(exc)})
            continue
        if example_xml is None:
            example_xml = xmls[stem].read_text(encoding="utf-8", errors="replace")[:1500]
        if ann["filename"] and Path(ann["filename"]).stem != stem:
            filename_field_mismatch += 1
        img = cv2.imread(str(images[stem]))
        if img is None:
            corrupt.append(stem)
            continue
        h, w = img.shape[:2]
        size_counts[f"{w}x{h}"] += 1
        if (ann["width"], ann["height"]) != (w, h):
            size_mismatch.append({"file": stem, "xml": [ann["width"], ann["height"]], "real": [w, h]})
        if not ann["objects"]:
            empty.append(stem)
        objs_per_image.append(len(ann["objects"]))
        seen = set()
        for o in ann["objects"]:
            class_counts[o["name"]] += 1
            seen.add(o["name"])
            if o["xmax"] <= o["xmin"] or o["ymax"] <= o["ymin"]:
                invalid_boxes.append({"file": stem, **o})
            elif o["xmin"] < 0 or o["ymin"] < 0 or o["xmax"] > w or o["ymax"] > h:
                out_of_bounds.append({"file": stem, **o})
        for c in seen:
            images_per_class[c] += 1

    n = len(objs_per_image)
    report.update({
        "parsed_images": n,
        "class_object_counts": dict(class_counts),
        "images_containing_class": dict(images_per_class),
        "image_sizes": dict(size_counts.most_common(10)),
        "objects_per_image": {
            "mean": round(sum(objs_per_image) / n, 2) if n else 0,
            "max": max(objs_per_image) if n else 0,
        },
        "corrupt_images": corrupt,
        "xml_parse_errors": xml_errors,
        "xml_size_mismatch_count": len(size_mismatch),
        "xml_size_mismatch_examples": size_mismatch[:10],
        "invalid_boxes_count": len(invalid_boxes),
        "invalid_boxes_examples": invalid_boxes[:10],
        "out_of_bounds_boxes_count": len(out_of_bounds),
        "out_of_bounds_examples": out_of_bounds[:10],
        "images_without_objects": len(empty),
        "xml_filename_field_mismatch": filename_field_mismatch,
        "example_xml": example_xml,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    printable = {k: v for k, v in report.items() if k != "example_xml"}
    print(json.dumps(printable, indent=2, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
