"""Veri seti dönüşüm testleri.  Çalıştırma (proje kökünden):  pytest dataset/tests -v

1) Birim test: VOC -> YOLO formülü ve kırpma.
2) Veri testi: Rastgele seçilen gerçek XML'lerdeki helmet/head kutuları, üretilen YOLO
   etiketlerinden geri hesaplanan piksel kutularıyla birebir eşleşmeli (sınıf karışmamalı).
3) Sızıntı testi: train/val/test arasında ortak dosya ve yakın-kopya grubu olmamalı.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dataset" / "scripts"))
from convert_voc_to_yolo import CLASS_MAP, dhash, parse_xml, voc_box_to_yolo  # noqa: E402

RAW = ROOT / "dataset" / "raw"
YOLO = ROOT / "dataset" / "yolo"
have_data = pytest.mark.skipif(not (YOLO / "data.yaml").exists(), reason="dönüştürülmüş veri yok")


def test_formula():
    xc, yc, w, h = voc_box_to_yolo(100, 50, 200, 150, 400, 200)
    assert (xc, yc, w, h) == pytest.approx((0.375, 0.5, 0.25, 0.5))


def test_clipping_and_degenerate():
    xc, yc, w, h = voc_box_to_yolo(-10, -10, 50, 50, 100, 100)   # sınır dışı -> kırpılır
    assert (xc, yc, w, h) == pytest.approx((0.25, 0.25, 0.5, 0.5))
    assert voc_box_to_yolo(10, 10, 11, 40, 100, 100) is None      # 1 px genişlik -> atılır


@have_data
def test_labels_match_xml():
    labels = {p.stem: p for p in YOLO.glob("labels/*/*.txt")}
    images = {p.stem: p for p in YOLO.glob("images/*/*")}
    xmls = {p.stem: p for p in RAW.rglob("*.xml")}
    stems = random.Random(0).sample(sorted(labels), 200)
    for s in stems:
        img = cv2.imread(str(images[s]))
        h, w = img.shape[:2]
        expected = sorted(
            (CLASS_MAP[n], round(x1), round(y1), round(x2), round(y2))
            for n, x1, y1, x2, y2 in parse_xml(xmls[s])
            if n in CLASS_MAP and voc_box_to_yolo(x1, y1, x2, y2, w, h) is not None
        )
        got = []
        for line in labels[s].read_text().split("\n"):
            if not line.strip():
                continue
            c, xc, yc, bw, bh = map(float, line.split())
            got.append((int(c), round((xc - bw / 2) * w), round((yc - bh / 2) * h),
                        round((xc + bw / 2) * w), round((yc + bh / 2) * h)))
        got.sort()
        assert len(got) == len(expected), s
        for g, e in zip(got, expected):
            assert g[0] == e[0], f"{s}: sınıf karıştı"
            # kırpma nedeniyle sınırda en fazla 1 px fark kabul edilir
            assert all(abs(a - b) <= 1 for a, b in zip(g[1:], e[1:])), (s, g, e)


@have_data
def test_every_image_has_label_and_values_valid():
    for split in ("train", "val", "test"):
        imgs = {p.stem for p in (YOLO / "images" / split).iterdir()}
        lbls = {p.stem for p in (YOLO / "labels" / split).iterdir()}
        assert imgs == lbls, split
    for p in YOLO.glob("labels/*/*.txt"):
        for line in p.read_text().split("\n"):
            if line.strip():
                c, *v = line.split()
                assert c in ("0", "1")
                assert all(0.0 <= float(x) <= 1.0 for x in v)


@have_data
def test_no_leakage_between_splits():
    members = json.loads((YOLO / "split_members.json").read_text())
    sets = {k: set(v) for k, v in members.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    report = json.loads((YOLO / "split_report.json").read_text())
    assert report["groups_spanning_multiple_splits"] == 0
    # bağımsız kontrol: test görsellerinin hiçbirinin train'de yakın kopyası olmamalı
    thr = report["hash_threshold"]
    tr = [dhash(cv2.imread(str(p))) for p in sorted((YOLO / "images" / "train").iterdir())]
    import numpy as np
    tr = np.array(tr, dtype=np.uint64)
    for p in sorted((YOLO / "images" / "test").iterdir()):
        h = np.uint64(dhash(cv2.imread(str(p))))
        assert int(np.bitwise_count(tr ^ h).min()) > thr, f"{p.name} train'de yakın kopyaya sahip"
