"""Cihaz üzerinde (sunucusuz) çalışan web/PWA sürümünün uçtan uca testi.

- Backend ÇALIŞTIRILMAZ: model yalnızca tarayıcıda (ONNX Runtime Web / WebAssembly) çalışır.
- Sayfa bir alt klasörden (/app/) sunulur: farklı bir adreste barındırıldığında da çalıştığı sınanır.
- Telefon boyutunda (390×844) tarayıcıda gerçek akış izlenir: görsel seç → analiz → sonuç.
- Ekranda görünen sayılar, aynı görsellerde Python/PyTorch modelinin (backend ile aynı kod)
  sonuçlarıyla karşılaştırılır. Büyük telefon fotoğrafı senaryosu için 4032×3024 bir JPEG de denenir.

Ön koşul:  cd mobile && npm run build:web
Kullanım:  python tests/ondevice_test.py --chrome /usr/bin/google-chrome
Çıktılar:  results/ondevice_results.json, results/screenshots/1x_*.png
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import random
import re
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app.detector import HelmetDetector, summarize  # noqa: E402

DIST = ROOT / "mobile" / "dist-web"
SHOTS = ROOT / "results" / "screenshots"


def serve(tmp_root: Path, port=8090):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_root))
    handler.extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                              ".wasm": "application/wasm", ".mjs": "text/javascript"}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def pick_images(tmp: Path):
    imgs = sorted((ROOT / "backend" / "tests" / "samples").glob("*.png"))
    test_dir = ROOT / "dataset" / "yolo" / "images" / "test"
    if test_dir.is_dir():
        imgs += random.Random(3).sample(sorted(test_dir.iterdir()), 7)
    # telefon fotoğrafı boyutunda JPEG (4032×3024): örnek görsel büyütülüp 4:3'e yerleştirilir
    src = cv2.imread(str(imgs[1]))
    big = cv2.resize(src, (3024, 3024), interpolation=cv2.INTER_CUBIC)
    canvas = cv2.copyMakeBorder(big, 0, 0, 504, 504, cv2.BORDER_CONSTANT, value=(200, 200, 200))
    big_path = tmp / "telefon_4032x3024.jpg"
    cv2.imwrite(str(big_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return imgs + [big_path]


def parse_counts(text: str):
    m = re.search(r"(\d+)\s*\n\s*Toplam kişi\s*\n\s*(\d+)\s*\n\s*Baretli\s*\n\s*(\d+)\s*\n\s*Baretsiz", text)
    ms = re.search(r"(\d+)\s*ms\s*\n\s*Tahmin süresi", text)
    unc = re.search(r"(\d+)\s*\n\s*Kontrol edin", text)   # kart yalnızca 0'dan büyükse görünür
    if not m:
        return None
    return {"total_heads": int(m[1]), "with_helmet": int(m[2]), "without_helmet": int(m[3]),
            "uncertain": int(unc[1]) if unc else 0, "inference_ms": int(ms[1]) if ms else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()
    if not (DIST / "index.html").exists():
        sys.exit("Önce: cd mobile && npm run build:web")

    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(DIST, tmp / "app")
    images = pick_images(tmp)
    srv = serve(tmp)
    det = HelmetDetector(ROOT / "model" / "weights" / "best.pt")
    det.load()
    SHOTS.mkdir(parents=True, exist_ok=True)

    rows, errors = [], []
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chrome) if args.chrome else pw.chromium.launch()
        ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                  is_mobile=True, has_touch=True, locale="tr-TR")
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        requests = []
        page.on("request", lambda r: requests.append(r.url))
        page.goto("http://127.0.0.1:8090/app/")
        page.get_by_text("BaretAsist", exact=True).wait_for()
        page.wait_for_timeout(300)
        page.screenshot(path=str(SHOTS / "10_cihazda_mod_ana_ekran.png"))

        for i, img in enumerate(images):
            page.get_by_text("Görsel Seç", exact=True).click()
            with page.expect_file_chooser() as fc:
                page.get_by_text("Galeriden Seç").click()
            fc.value.set_files(str(img))
            page.get_by_text("Galeriden bir şantiye", exact=False).wait_for(state="hidden")
            held = []
            if i == 0:
                # ilk analizde model indirilirken görünen ekranı yakalamak için istek kısa süre bekletilir
                page.route("**/model/best.b64.txt", lambda route: held.append(route))
            page.get_by_text("Bu Görselle Analiz Et").click()
            if i == 0:
                page.get_by_text("Yapay zekâ motoru yükleniyor", exact=False).wait_for(timeout=30000)
                for _ in range(100):
                    if held:
                        break
                    page.wait_for_timeout(100)
                page.screenshot(path=str(SHOTS / "11_cihazda_model_yukleniyor.png"))
                held[0].continue_()
                page.unroute("**/model/best.b64.txt")
            page.get_by_text("Yeni Görsel Analiz Et").wait_for(timeout=120000)
            page.wait_for_timeout(300)
            ui = parse_counts(page.inner_text("body"))
            if i == 1:
                page.screenshot(path=str(SHOTS / "12_cihazda_sonuc.png"))
            if ui and ui["uncertain"] > 0 and ui["without_helmet"] == 0 and not (SHOTS / "13_cihazda_kontrol_edin.png").exists():
                page.screenshot(path=str(SHOTS / "13_cihazda_kontrol_edin.png"))
            bgr = cv2.imread(str(img))
            py = summarize(det.predict(bgr)[0])
            keys = ("total_heads", "with_helmet", "without_helmet", "uncertain")
            rows.append({"image": img.name, "size": f"{bgr.shape[1]}x{bgr.shape[0]}", "on_device": ui,
                         "python_pytorch": {k: py[k] for k in keys},
                         "same_counts": ui is not None and all(ui[k] == py[k] for k in keys)})
            print(rows[-1])
            page.get_by_text("Yeni Görsel Analiz Et").click()
            page.get_by_text("BaretAsist", exact=True).wait_for()
        browser.close()
    srv.shutdown()

    external = sorted({u for u in requests if not u.startswith("http://127.0.0.1:8090/") and not u.startswith(("data:", "blob:"))})
    result = {
        "backend_running": False,
        "served_from_subpath": "/app/",
        "images": rows,
        "same_counts": f"{sum(r['same_counts'] for r in rows)}/{len(rows)}",
        "page_errors": errors,
        "requests_to_other_hosts": external,
        "note": "Sayılar ekranda görünen değerlerden okunmuştur. inference_ms masaüstü Chrome (2 vCPU) içindir; iPhone'da farklı olabilir.",
    }
    (ROOT / "results" / "ondevice_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in result.items() if k != "images"}, indent=2, ensure_ascii=False))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
