"""Uçtan uca test: canlı FastAPI sunucusu + mobil uygulamanın gerçek API istemcisi.

1. uvicorn ile backend başlatılır (gerçek best.pt yüklenir).
2. tests/mobile_api_client.cjs, mobile/src/api.ts'yi derleyip sunucuya görsel yükler.
3. Sunucunun döndürdüğü sayımlar (a) tespit listesiyle, (b) modelin doğrudan tahminiyle,
   (c) varsa veri setindeki gerçek etiketlerle karşılaştırılır.
4. Sonuçlar results/e2e/ ve results/e2e_results.json dosyalarına yazılır.

Kullanım (proje kökünden):  python tests/e2e_test.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app.detector import HelmetDetector, summarize  # noqa: E402

SAMPLES = ROOT / "backend" / "tests" / "samples"
LABELS = ROOT / "dataset" / "yolo" / "labels" / "test"
PORT = 8765
URL = f"http://127.0.0.1:{PORT}"


def gt_counts(stem: str):
    p = LABELS / f"{stem}.txt"
    if not p.exists():
        return None
    cls = [ln.split()[0] for ln in p.read_text().split("\n") if ln.strip()]
    return {"helmet": cls.count("0"), "head": cls.count("1")}


def main():
    images = sorted(p for p in SAMPLES.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    assert len(images) >= 3, "backend/tests/samples altında en az 3 görsel olmalı"
    out_dir = ROOT / "results" / "e2e"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                               "--port", str(PORT)], cwd=ROOT / "backend", env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                    if json.load(r).get("model_loaded"):
                        break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        else:
            raise SystemExit("Sunucu 120 sn içinde hazır olmadı")

        node = subprocess.run(["node", str(ROOT / "tests" / "mobile_api_client.cjs"), URL, str(out_dir),
                               *map(str, images)], capture_output=True, text=True, timeout=600)
        if node.returncode != 0:
            raise SystemExit(f"Mobil istemci hatası:\n{node.stderr}")
        report = json.loads(node.stdout)
    finally:
        server.terminate()
        server.wait(timeout=20)

    # Doğrudan model tahmini ile karşılaştırma (aynı ağırlık, aynı eşikler)
    det = HelmetDetector(ROOT / "model" / "weights" / "best.pt")
    det.load()
    checks = []
    for r in report["images"]:
        img = cv2.imread(str(SAMPLES / r["image"]))
        direct = summarize(det.predict(img)[0])
        gt = gt_counts(Path(r["image"]).stem)
        dets = r["detections"]
        c = {
            "image": r["image"],
            "api": {k: r[k] for k in ("total_heads", "with_helmet", "without_helmet", "uncertain", "compliance_rate", "safety_status")},
            "ground_truth": gt,
            "round_trip_ms": r["round_trip_ms"],
            "server_inference_ms": r["inference_ms"],
            "ok_counts_match_detection_list": (
                r["with_helmet"] == sum(d["class"] == "helmet" and not d["uncertain"] for d in dets)
                and r["uncertain"] == sum(d["uncertain"] for d in dets)
                and r["without_helmet"] == sum(d["class"] == "head" for d in dets)
                and r["total_heads"] == len(dets)),
            "ok_matches_direct_model": all(direct[k] == r[k] for k in ("total_heads", "with_helmet", "without_helmet", "uncertain")),
            "ok_annotated_image": r["annotated_image_bytes"] > 1000,
        }
        checks.append(c)

    errs = report["errors"]
    error_checks = {
        "wrong_type_415": isinstance(errs["wrong_type"], dict) and errs["wrong_type"].get("status") == 415,
        "corrupt_422": isinstance(errs["corrupt"], dict) and errs["corrupt"].get("status") == 422,
        "unreachable_message": isinstance(errs["unreachable"], dict) and "ulaşılamadı" in errs["unreachable"]["message"],
    }
    all_ok = report["health"]["model_loaded"] and all(
        c["ok_counts_match_detection_list"] and c["ok_matches_direct_model"] and c["ok_annotated_image"] for c in checks
    ) and all(error_checks.values())

    result = {"passed": bool(all_ok), "health": report["health"], "images": checks,
              "error_handling": {"checks": error_checks, "messages_shown_to_user": errs}}
    (ROOT / "results" / "e2e_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
