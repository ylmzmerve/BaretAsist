/*
 * Cihaz üzerinde (çevrimdışı) çıkarım – web/PWA sürümü.
 *
 * Model (best.onnx) telefonun/bilgisayarın kendi tarayıcısında ONNX Runtime Web (WebAssembly)
 * ile çalışır; sunucuya görsel gönderilmez. Ön ve son işleme, Python tarafında 750 test görselinde
 * PyTorch ile birebir doğrulanmış model/export.py ile AYNIDIR:
 *   letterbox 416 (dolgu 114) → RGB / 255 → NCHW [1,3,416,416]
 *   çıkış [1,6,3549] → skor ≥ 0.35 → sınıf bazında NMS (IoU 0.5) → orijinal koordinatlar
 * Sonuç, sunucunun /predict yanıtıyla aynı biçimde (PredictResponse) döndürülür; böylece
 * sonuç ekranı iki modda da aynı kodla çalışır.
 *
 * Model, scripts/build-web.js tarafından model/best.b64.txt olarak (best.onnx'in base64 hâli) eklenir.
 * ONNX Runtime Web, Metro paketine dahil edilmez: derleme sırasında ort/ klasörüne kopyalanır
 * (scripts/build-web.js) ve çalışma anında <script> ile yüklenir.
 */
import type { Detection, PickedImage, PredictResponse } from './types';

const IMGSZ = 416;
const CONF = 0.35;
const IOU = 0.5;
// Güveni bunun altındaki "baretli" tespitler güvenli sayılmaz → "Kontrol edin"
// (backend/app/config.py HELMET_CONFIRM_THRESHOLD ile aynı; doğrulama kümesinde seçildi)
const HELMET_CONFIRM = 0.55;
const NAMES = ['helmet', 'head'] as const;
const LABEL_TR = { helmet: 'Baretli', head: 'Baretsiz' } as const;
const COLOR = { helmet: '#2E9E4B', head: '#DC2828' } as const;
const UNCERTAIN_COLOR = '#D97706';

export const onDeviceSupported = true;

type Progress = (stage: string, fraction?: number) => void;

let sessionPromise: Promise<any> | null = null;

function baseUrl(): string {
  // index.html'nin bulunduğu klasör (sayfa hangi yolda barındırılırsa barındırılsın çalışır)
  const href = window.location.href.split('#')[0].split('?')[0];
  return href.substring(0, href.lastIndexOf('/') + 1);
}

function loadScript(src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    if ((window as any).ort) return resolve();
    const s = document.createElement('script');
    s.src = src;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error('ONNX Runtime yüklenemedi'));
    document.head.appendChild(s);
  });
}

async function fetchWithProgress(url: string, onProgress?: Progress): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Model dosyası indirilemedi (HTTP ${res.status})`);
  const total = Number(res.headers.get('Content-Length')) || 16_910_000;
  if (!res.body) return res.arrayBuffer();
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress?.('Model indiriliyor', Math.min(1, received / total));
  }
  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out.buffer;
}

async function getSession(onProgress?: Progress) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const base = baseUrl();
      onProgress?.('Yapay zekâ motoru yükleniyor');
      await loadScript(`${base}ort/ort.wasm.min.js`);
      const ort = (window as any).ort;
      ort.env.wasm.wasmPaths = `${base}ort/`;
      ort.env.wasm.numThreads = 1;      // SharedArrayBuffer gerektirmesin (iPhone Safari uyumu)
      ort.env.wasm.proxy = false;
      // model, .onnx'i servis etmeyen sunucularda da çalışsın diye base64 metin olarak gelir
      const b64 = new TextDecoder().decode(await fetchWithProgress(`${base}model/best.b64.txt`, onProgress));
      onProgress?.('Model hazırlanıyor');
      const bin = atob(b64.trim());
      const model = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) model[i] = bin.charCodeAt(i);
      return ort.InferenceSession.create(model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    })().catch((e) => { sessionPromise = null; throw e; });
  }
  return sessionPromise;
}

function loadImage(uri: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Görsel çözümlenemedi; dosya bozuk veya görsel değil.'));
    img.src = uri;
  });
}

/** export.py: letterbox() ile aynı hesap */
function letterbox(img: HTMLImageElement) {
  const w = img.naturalWidth, h = img.naturalHeight;
  const r = Math.min(IMGSZ / h, IMGSZ / w);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const top = Math.round((IMGSZ - nh) / 2 - 0.1), left = Math.round((IMGSZ - nw) / 2 - 0.1);
  const c = document.createElement('canvas');
  c.width = IMGSZ; c.height = IMGSZ;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, IMGSZ, IMGSZ);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, left, top, nw, nh);
  const { data } = ctx.getImageData(0, 0, IMGSZ, IMGSZ);
  const n = IMGSZ * IMGSZ;
  const t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    t[i] = data[i * 4] / 255;            // R
    t[n + i] = data[i * 4 + 1] / 255;    // G
    t[2 * n + i] = data[i * 4 + 2] / 255; // B
  }
  return { tensor: t, r, dx: left, dy: top, w, h };
}

function iou(a: number[], b: number[]) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return u > 0 ? inter / u : 0;
}

/** export.py: postprocess() ile aynı hesap */
function postprocess(out: Float32Array, nAnchors: number, r: number, dx: number, dy: number, w: number, h: number): Detection[] {
  const cands: { c: number; s: number; box: number[] }[] = [];
  for (let k = 0; k < nAnchors; k++) {
    const p0 = out[4 * nAnchors + k], p1 = out[5 * nAnchors + k];
    const c = p1 > p0 ? 1 : 0;
    const s = c ? p1 : p0;
    if (s < CONF) continue;
    const cx = out[k], cy = out[nAnchors + k], bw = out[2 * nAnchors + k], bh = out[3 * nAnchors + k];
    cands.push({ c, s, box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] });
  }
  const dets: Detection[] = [];
  for (const cls of [0, 1]) {
    const list = cands.filter((d) => d.c === cls).sort((a, b) => b.s - a.s);
    const keep: typeof list = [];
    for (const d of list) if (keep.every((k) => iou(k.box, d.box) <= IOU)) keep.push(d);
    for (const d of keep) {
      const clamp = (v: number, m: number) => Math.max(0, Math.min(m, v));
      const x1 = clamp((d.box[0] - dx) / r, w), x2 = clamp((d.box[2] - dx) / r, w);
      const y1 = clamp((d.box[1] - dy) / r, h), y2 = clamp((d.box[3] - dy) / r, h);
      const name = NAMES[cls];
      const conf = Math.round(d.s * 1000) / 1000;
      const unsure = name === 'helmet' && d.s < HELMET_CONFIRM;
      dets.push({ class: name, label_tr: unsure ? 'Kontrol edin' : LABEL_TR[name], confidence: conf,
                  bbox: [Math.round(x1), Math.round(y1), Math.round(x2), Math.round(y2)], uncertain: unsure });
    }
  }
  return dets.sort((a, b) => a.bbox[0] - b.bbox[0] || a.bbox[1] - b.bbox[1]);
}

/** backend/app/detector.py: draw() ile aynı görünüm */
function drawAnnotated(img: HTMLImageElement, dets: Detection[]): string {
  const w = img.naturalWidth, h = img.naturalHeight;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(img, 0, 0);
  const thick = Math.max(2, Math.round(Math.min(w, h) / 300));
  const font = Math.max(11, Math.round(Math.min(w, h) / 32));
  ctx.font = `600 ${font}px system-ui, sans-serif`;
  ctx.textBaseline = 'bottom';
  for (const d of dets) {
    const [x1, y1, x2, y2] = d.bbox;
    const col = d.uncertain ? UNCERTAIN_COLOR : COLOR[d.class];
    ctx.strokeStyle = col;
    ctx.lineWidth = thick;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const text = `${d.label_tr} ${d.confidence.toFixed(2)}`;
    const tw = ctx.measureText(text).width + 6;
    const ty = y1 - font - 4 > 0 ? y1 : y1 + font + 6;
    ctx.fillStyle = col;
    ctx.fillRect(x1, ty - font - 4, tw, font + 4);
    ctx.fillStyle = '#fff';
    ctx.fillText(text, x1 + 3, ty - 1);
  }
  return c.toDataURL('image/jpeg', 0.85).split(',')[1];
}

export async function analyzeOnDevice(image: PickedImage, onProgress?: Progress): Promise<PredictResponse> {
  const session = await getSession(onProgress);
  onProgress?.('Görsel analiz ediliyor');
  const img = await loadImage(image.uri);
  const t0 = performance.now();
  const lb = letterbox(img);
  const ort = (window as any).ort;
  const input = new ort.Tensor('float32', lb.tensor, [1, 3, IMGSZ, IMGSZ]);
  const result = await session.run({ [session.inputNames[0]]: input });
  const out = result[session.outputNames[0]];
  const dets = postprocess(out.data as Float32Array, out.dims[2], lb.r, lb.dx, lb.dy, lb.w, lb.h);
  const ms = performance.now() - t0;
  // backend/app/detector.py: summarize() ile aynı kurallar
  const withHelmet = dets.filter((d) => d.class === 'helmet' && !d.uncertain).length;
  const uncertain = dets.filter((d) => d.uncertain).length;
  const withoutHelmet = dets.filter((d) => d.class === 'head').length;
  const total = dets.length;
  return {
    total_heads: total,
    with_helmet: withHelmet,
    without_helmet: withoutHelmet,
    uncertain,
    compliance_rate: total ? Math.round((1000 * withHelmet) / total) / 10 : null,
    safety_status: total === 0 ? 'no_person' : withoutHelmet > 0 ? 'violation' : uncertain > 0 ? 'needs_check' : 'safe',
    image_width: lb.w,
    image_height: lb.h,
    inference_ms: Math.round(ms * 10) / 10,
    detections: dets,
    annotated_image: drawAnnotated(img, dets),
  };
}
