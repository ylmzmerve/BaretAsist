"""YOLOv8n eğitim scripti.

COCO üzerinde önceden eğitilmiş yolov8n.pt ağırlığından başlayarak (transfer learning)
baret veri setinde ince ayar yapar. En iyi ağırlık model/weights/best.pt'ye kopyalanır.

Kullanım (proje kökünden):
    # CPU, kısa eğitim
    python model/train.py --epochs 10 --imgsz 416 --batch 16 --device cpu
    # GPU (Colab), tam eğitim
    python model/train.py --epochs 60 --imgsz 640 --batch 32 --device 0
    # v2: ek veriyle v1'den ince ayar
    python model/train.py --data dataset/yolo_v2/data.yaml --weights model/weights/best.pt \
        --epochs 6 --warmup-epochs 1 --name baret_yolov8n_v2 --save-as best_v2.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "dataset" / "yolo" / "data.yaml")
    ap.add_argument("--weights", default=str(ROOT / "model" / "weights" / "yolov8n.pt"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--warmup-epochs", type=float, default=3.0,
                    help="Isınma epoch sayısı (eğitilmiş bir modelden ince ayarda 1 yeterli)")
    ap.add_argument("--fraction", type=float, default=1.0, help="Eğitim verisinin kullanılacak oranı")
    ap.add_argument("--name", default="baret_yolov8n")
    ap.add_argument("--save-as", default="best.pt",
                    help="model/weights altına kopyalanacak dosya adı (temel model için farklı ad verin)")
    args = ap.parse_args()

    # Yerel önceden eğitilmiş ağırlık yoksa Ultralytics 'yolov8n.pt'yi kendisi indirir
    # .yaml verilirse model rastgele ağırlıklarla SIFIRDAN kurulur (temel yöntem karşılaştırması).
    # Yerel ön-eğitimli ağırlık yoksa Ultralytics 'yolov8n.pt'yi kendisi indirir.
    if args.weights.endswith(".yaml"):
        weights = args.weights
    else:
        weights = args.weights if Path(args.weights).is_file() else "yolov8n.pt"
    model = YOLO(weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        fraction=args.fraction,
        pretrained=not weights.endswith(".yaml"),
        project=str(ROOT / "model" / "runs"),
        name=args.name,
        exist_ok=True,
        seed=42,
        deterministic=True,
        plots=True,
        # Baretler küçük nesneler; yatay çevirme anlamlı, dikey çevirme anlamsız
        fliplr=0.5,
        flipud=0.0,
        close_mosaic=max(1, min(10, args.epochs // 3)),
        warmup_epochs=args.warmup_epochs,
    )
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    dest = ROOT / "model" / "weights" / args.save_as
    shutil.copy2(best, dest)
    info = {"run_dir": str(run_dir), "best": str(dest), **vars(args)}
    info["data"] = str(info["data"])
    (ROOT / "results").mkdir(exist_ok=True)
    cfg_name = "train_config.json" if args.save_as == "best.pt" else f"train_config_{Path(args.save_as).stem}.json"
    (ROOT / "results" / cfg_name).write_text(json.dumps(info, indent=2))
    print(f"En iyi ağırlık kopyalandı: {dest}")


if __name__ == "__main__":
    main()
