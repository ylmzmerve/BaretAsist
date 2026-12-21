"""Sunucu modu uçtan uca testi: backend uygulamayı kendisi sunar, telefon tarayıcıdan bağlanır.

Senaryo (sunumdaki demo ile aynı):
  1. Backend 0.0.0.0:<port> adresinde başlatılır (backend/web_app içindeki uygulamayı /app'te sunar).
  2. Uygulama, makinenin AĞ IP adresiyle (telefonun yapacağı gibi) telefon boyutunda tarayıcıda açılır.
  3. Uygulamanın sunucuyu kendiliğinden bulup "Sunucuda" moduna geçtiği doğrulanır.
  4. 3 görsel analiz edilir: her analizde /predict isteği gittiği, modelin telefona İNDİRİLMEDİĞİ
     ve ekrandaki sayıların Python/PyTorch sonuçlarıyla aynı olduğu kontrol edilir.
  5. Sunucu kapatılınca uygulamanın kullanıcıya hata mesajı gösterdiği doğrulanır.

Ön koşul: cd mobile && npm run build:web:backend
Kullanım: python tests/server_mode_web_test.py --chrome /usr/bin/google-chrome
Çıktılar: results/server_mode_results.json, results/screenshots/14_*.png, 15_*.png, 16_*.png
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app.detector import HelmetDetector, summarize  # noqa: E402

SAMPLES = sorted((ROOT / "backend" / "tests" / "samples").glob("*.png"))
SHOTS = ROOT / "results" / "screenshots"
PORT = 8766
KEYS = ("total_heads", "with_helmet", "without_helmet", "uncertain")


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def parse_counts(text: str):
    m = re.search(r"(\d+)\s*\n\s*Toplam kişi\s*\n\s*(\d+)\s*\n\s*Baretli\s*\n\s*(\d+)\s*\n\s*Baretsiz", text)
    unc = re.search(r"(\d+)\s*\n\s*Kontrol edin", text)
    if not m:
        return None
    return {"total_heads": int(m[1]), "with_helmet": int(m[2]), "without_helmet": int(m[3]),
            "uncertain": int(unc[1]) if unc else 0}


def start_server():
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", str(PORT)],
                            cwd=ROOT / "backend", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env={**os.environ, "NO_PROXY": "*"})
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.load(r)["model_loaded"]:
                    return proc
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise SystemExit("sunucu açılmadı")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()
    if not (ROOT / "backend" / "web_app" / "index.html").exists():
        sys.exit("Önce: cd mobile && npm run build:web:backend")
    ip = lan_ip()
    base = f"http://{ip}:{PORT}"
    det = HelmetDetector(ROOT / "model" / "weights" / "best.pt")
    det.load()
    SHOTS.mkdir(parents=True, exist_ok=True)
    server = start_server()
    rows, errors, requests = [], [], []
    result = {}
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            kw = {"args": ["--no-proxy-server"]}
            browser = pw.chromium.launch(executable_path=args.chrome, **kw) if args.chrome else pw.chromium.launch(**kw)
            ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                      is_mobile=True, has_touch=True, locale="tr-TR")
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("request", lambda r: requests.append(r.url))
            page.goto(base + "/")                                    # kök adres → /app/ yönlendirmesi
            page.get_by_text("BaretAsist", exact=True).wait_for()
            page.get_by_text("Bağlantıyı Test Et").wait_for(timeout=15000)   # yalnızca sunucu modunda görünür
            address = page.locator("input").first.input_value()
            page.get_by_text("Bağlantıyı Test Et").click()
            page.get_by_text("Bağlantı başarılı, model hazır.").wait_for()
            page.wait_for_timeout(300)
            page.screenshot(path=str(SHOTS / "14_sunucudan_acilan_ana_ekran.png"))
            result["opened_url"] = page.url.replace(ip, "<IP>")
            result["auto_server_mode"] = True
            result["server_address_field"] = address.replace(ip, "<IP>")

            for i, img in enumerate(SAMPLES):
                n_pred = sum("/predict" in u for u in requests)
                page.get_by_text("Görsel Seç", exact=True).click()
                with page.expect_file_chooser() as fc:
                    page.get_by_text("Galeriden Seç").click()
                fc.value.set_files(str(img))
                page.get_by_text("Galeriden bir şantiye", exact=False).wait_for(state="hidden")
                page.get_by_text("Bu Görselle Analiz Et").click()
                page.get_by_text("Yeni Görsel Analiz Et").wait_for(timeout=60000)
                page.wait_for_timeout(300)
                if i == 1:
                    page.screenshot(path=str(SHOTS / "15_sunucu_modu_sonuc.png"))
                ui = parse_counts(page.inner_text("body"))
                py = summarize(det.predict(cv2.imread(str(img)))[0])
                rows.append({"image": img.name, "ui": ui, "python": {k: py[k] for k in KEYS},
                             "predict_request_sent": sum("/predict" in u for u in requests) > n_pred,
                             "same_counts": ui is not None and all(ui[k] == py[k] for k in KEYS)})
                page.get_by_text("Yeni Görsel Analiz Et").click()
                page.get_by_text("BaretAsist", exact=True).wait_for()

            # sunucu kapanınca: kullanıcıya anlaşılır hata mesajı
            server.terminate()
            server.wait(timeout=20)
            page.get_by_text("Görsel Seç", exact=True).click()
            with page.expect_file_chooser() as fc:
                page.get_by_text("Galeriden Seç").click()
            fc.value.set_files(str(SAMPLES[0]))
            page.get_by_text("Galeriden bir şantiye", exact=False).wait_for(state="hidden")
            page.get_by_text("Bu Görselle Analiz Et").click()
            page.get_by_text("Analiz yapılamadı").wait_for(timeout=70000)
            page.wait_for_timeout(300)
            page.screenshot(path=str(SHOTS / "16_sunucu_kapali_hata.png"))
            result["server_down_message_shown"] = True
            browser.close()
    finally:
        if server.poll() is None:
            server.terminate()
    result.update({
        "accessed_via": "makinenin ağ IP adresi (telefonun yapacağı gibi)",
        "images": rows,
        "same_counts": f"{sum(r['same_counts'] for r in rows)}/{len(rows)}",
        "all_predict_requests_sent": all(r["predict_request_sent"] for r in rows),
        "model_downloaded_to_phone": any("best.b64.txt" in u for u in requests),
        "page_errors": errors,
    })
    result["passed"] = (result["same_counts"] == f"{len(rows)}/{len(rows)}" and result["all_predict_requests_sent"]
                        and not result["model_downloaded_to_phone"] and not errors)
    (ROOT / "results" / "server_mode_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
