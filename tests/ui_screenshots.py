"""Mobil arayüzün ekran görüntülerini alır ve backend'in bellek/süre ölçümünü yapar.

Uygulamanın web derlemesi (Expo web, aynı React Native kodu) telefon boyutundaki
(390×844, iPhone 12/13/14 boyutu) bir tarayıcı penceresinde açılır ve gerçek akış izlenir:
ana ekran → bağlantı testi → görsel seçme → analiz → sonuç → hata durumu.
Backend gerçek modelle çalışır; sonuçlar sahte değildir.

Ön koşul:
    cd mobile && EXPO_PUBLIC_API_URL=http://127.0.0.1:8000 npx expo export --platform web --output-dir /tmp/webdist
    pip install playwright psutil   (ve bir Chrome/Chromium)
Kullanım:
    python tests/ui_screenshots.py --web /tmp/webdist --chrome /usr/bin/google-chrome
Çıktılar: results/screenshots/*.png, results/performance.json
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "backend" / "tests" / "samples"
OUT = ROOT / "results" / "screenshots"
API = "http://127.0.0.1:8000"


def start_backend():
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
                            cwd=ROOT / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"{API}/health", timeout=2) as r:
                if json.load(r)["model_loaded"]:
                    return proc
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise SystemExit("backend açılmadı")


def start_static(web_dir: Path, port=8081):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web_dir))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def measure_performance(proc: subprocess.Popen) -> dict:
    """Model yüklü backend'in bellek kullanımı ve istek süreleri (gerçek görsellerle)."""
    p = psutil.Process(proc.pid)
    idle = p.memory_info().rss
    peak = idle
    times = []
    files = sorted(SAMPLES.iterdir())
    import mimetypes
    for i in range(30):
        f = files[i % len(files)]
        boundary = "----baretasist"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{f.name}\"\r\n"
                f"Content-Type: {mimetypes.guess_type(f.name)[0]}\r\n\r\n").encode() + f.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{API}/predict", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req) as r:
            resp = json.load(r)
        times.append((time.perf_counter() - t0) * 1000)
        peak = max(peak, p.memory_info().rss)
    return {
        "backend_rss_after_model_load_mb": round(idle / 1e6, 1),
        "backend_rss_peak_during_30_requests_mb": round(peak / 1e6, 1),
        "request_round_trip_ms": {"median": round(statistics.median(times), 1), "min": round(min(times), 1),
                                  "max": round(max(times), 1), "n": len(times)},
        "server_inference_ms_last": resp["inference_ms"],
        "response_size_kb_last": round(len(json.dumps(resp)) / 1024, 1),
        "model_file_mb": round((ROOT / "model" / "weights" / "best.pt").stat().st_size / 1e6, 2),
        "hardware": f"{psutil.cpu_count()} çekirdekli CPU, GPU yok",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", type=Path, required=True)
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    backend = start_backend()
    static = start_static(args.web)
    try:
        perf = measure_performance(backend)
        (ROOT / "results" / "performance.json").write_text(json.dumps(perf, indent=2, ensure_ascii=False))
        print(json.dumps(perf, indent=2, ensure_ascii=False))

        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=args.chrome) if args.chrome else pw.chromium.launch()
            ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                      is_mobile=True, has_touch=True, locale="tr-TR")
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            def shot(name):
                page.wait_for_timeout(400)
                page.screenshot(path=str(OUT / f"{name}.png"))
                print("ekran görüntüsü:", name)

            page.goto("http://127.0.0.1:8081/")
            page.get_by_text("BaretAsist", exact=True).wait_for()
            # web sürümü "Bu cihazda" modunda açılır; bu test sunucu akışını sınar
            page.get_by_text("Sunucuda", exact=True).click()
            shot("01_ana_ekran")

            page.get_by_text("Bağlantıyı Test Et").click()
            page.get_by_text("Bağlantı başarılı, model hazır.").wait_for()
            shot("02_baglanti_testi")

            held = []

            def analyze(sample: str, prefix: str, hold=False):
                page.get_by_text("Görsel Seç", exact=True).click()
                page.get_by_text("Galeriden Seç").wait_for()
                if prefix == "a":
                    shot("03_gorsel_secme_bos")
                with page.expect_file_chooser() as fc:
                    page.get_by_text("Galeriden Seç").click()
                fc.value.set_files(str(SAMPLES / sample))
                page.get_by_text("Galeriden bir şantiye", exact=False).wait_for(state="hidden")
                if prefix == "a":
                    shot("04_gorsel_onizleme")
                if hold:
                    # yükleniyor ekranını yakalayabilmek için istek, ekran görüntüsü alınana kadar bekletilir
                    page.route("**/predict", lambda route: held.append(route))
                page.get_by_text("Bu Görselle Analiz Et").click()

            analyze("hard_hat_workers1108.png", "a", hold=True)
            page.get_by_text("Görsel analiz ediliyor…").wait_for()
            for _ in range(50):
                if held:
                    break
                page.wait_for_timeout(100)
            shot("05_analiz_yukleniyor")
            held[0].continue_()
            page.get_by_text("Yeni Görsel Analiz Et").wait_for(timeout=30000)
            page.unroute("**/predict")
            shot("06_sonuc_ihlal_ust")
            page.mouse.move(195, 600)
            page.mouse.wheel(0, 2000)
            shot("07_sonuc_ihlal_alt")

            page.get_by_text("Yeni Görsel Analiz Et").click()
            analyze("hard_hat_workers1043.png", "b")
            page.get_by_text("Yeni Görsel Analiz Et").wait_for(timeout=30000)
            shot("08_sonuc_guvenli")

            # hata durumu: sunucuya ulaşılamıyor
            page.get_by_text("Yeni Görsel Analiz Et").click()
            page.locator("input").first.fill("http://127.0.0.1:9")
            analyze("hard_hat_workers4732.png", "c")
            page.get_by_text("Analiz yapılamadı").wait_for(timeout=30000)
            shot("09_hata_sunucuya_ulasilamadi")

            print("sayfa hataları:", errors or "yok")
            browser.close()
    finally:
        static.shutdown()
        backend.terminate()
        backend.wait(timeout=20)


if __name__ == "__main__":
    main()
