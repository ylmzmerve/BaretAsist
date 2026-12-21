/*
 * Telefonda çalışan, sunucusuz web/PWA sürümünü derler.
 *
 *   node scripts/build-web.js [çıktı-klasörü]      (varsayılan: dist-web)
 *
 * 1. Aynı React Native kodunu Expo ile web için derler.
 * 2. Yolları göreli yapar: sayfa hangi adreste/klasörde barındırılırsa barındırılsın çalışır.
 * 3. ONNX Runtime Web dosyalarını (ort/) ve modeli (model/best.b64.txt = best.onnx, base64) ekler.
 * 4. iPhone'da Safari → Paylaş → "Ana Ekrana Ekle" ile uygulama gibi açılması için
 *    manifest ve apple-touch-icon ekler.
 */
const { execSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const MOBILE = path.resolve(__dirname, '..');
const ROOT = path.resolve(MOBILE, '..');
const OUT = path.resolve(MOBILE, process.argv[2] || 'dist-web');

const model = path.join(ROOT, 'model', 'weights', 'best.onnx');
if (!fs.existsSync(model)) {
  console.error(`Model bulunamadı: ${model}\nÖnce proje kökünde "python model/export.py" çalıştırın.`);
  process.exit(1);
}

fs.rmSync(OUT, { recursive: true, force: true });
execSync(`npx expo export --platform web --output-dir "${OUT}"`, { cwd: MOBILE, stdio: 'inherit' });

// 2) göreli yollar + PWA etiketleri
// "_" ile başlayan klasör adlarını bazı barındırma servisleri (ör. Claude artifact) kabul etmez:
// _expo/static/js/web/*.js → js/*.js
const jsDir = path.join(OUT, '_expo', 'static', 'js', 'web');
fs.mkdirSync(path.join(OUT, 'js'), { recursive: true });
for (const f of fs.readdirSync(jsDir)) fs.renameSync(path.join(jsDir, f), path.join(OUT, 'js', f));
fs.rmSync(path.join(OUT, '_expo'), { recursive: true, force: true });
const indexPath = path.join(OUT, 'index.html');
let html = fs.readFileSync(indexPath, 'utf8');
html = html
  .replace(/\/_expo\/static\/js\/web\//g, '/js/')
  .replace('<html lang="en">', '<html lang="tr">')
  .replace(/(src|href)="\/(?!\/)/g, '$1="./')
  .replace(
    '<title>BaretAsist</title>',
    [
      '<title>BaretAsist</title>',
      '<meta name="claude:search" content="BaretAsist iş güvenliği baret tespiti uygulaması. Şantiye fotoğrafı seçilir veya çekilir; YOLOv8n modeli cihazın kendisinde çalışarak her kişinin baret takıp takmadığını yeşil ve kırmızı kutularla gösterir. Sarı vurgulu, sade bir mobil uygulama arayüzü.">',
      '<meta name="description" content="YOLOv8n ile cihaz üzerinde baret tespiti">',
      '<meta name="theme-color" content="#F4F5F7">',
      '<meta name="apple-mobile-web-app-capable" content="yes">',
      '<meta name="mobile-web-app-capable" content="yes">',
      '<meta name="apple-mobile-web-app-title" content="BaretAsist">',
      '<meta name="apple-mobile-web-app-status-bar-style" content="default">',
      '<link rel="apple-touch-icon" href="./icon.png">',
      '<link rel="manifest" href="./manifest.json">',
    ].join('\n    '),
  );
fs.writeFileSync(indexPath, html);

fs.copyFileSync(path.join(MOBILE, 'assets', 'icon.png'), path.join(OUT, 'icon.png'));
fs.writeFileSync(
  path.join(OUT, 'manifest.json'),
  JSON.stringify({
    name: 'BaretAsist – Baret Tespiti',
    short_name: 'BaretAsist',
    lang: 'tr',
    start_url: './',
    display: 'standalone',
    background_color: '#F4F5F7',
    theme_color: '#F4F5F7',
    icons: [{ src: './icon.png', sizes: '1024x1024', type: 'image/png', purpose: 'any' }],
  }, null, 2),
);

// 3) ONNX Runtime Web + model
const ortDist = path.join(MOBILE, 'node_modules', 'onnxruntime-web', 'dist');
fs.mkdirSync(path.join(OUT, 'ort'), { recursive: true });
for (const f of ['ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  fs.copyFileSync(path.join(ortDist, f), path.join(OUT, 'ort', f));
}
// Model base64 metin olarak eklenir: .onnx uzantısını servis etmeyen barındırma servislerinde
// (ör. Claude artifact) de çalışsın diye. Uygulama indirip baytlara geri çözer (ondevice.web.ts).
fs.mkdirSync(path.join(OUT, 'model'), { recursive: true });
fs.writeFileSync(path.join(OUT, 'model', 'best.b64.txt'), fs.readFileSync(model).toString('base64'));
fs.rmSync(path.join(OUT, 'metadata.json'), { force: true });

const size = (p) => fs.statSync(p).size;
const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) =>
  e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]);
const files = walk(OUT);
console.log(`\nWeb/PWA sürümü hazır: ${OUT}`);
for (const f of files) console.log(`  ${path.relative(OUT, f)}  ${(size(f) / 1e6).toFixed(2)} MB`);
console.log(`  toplam ${(files.reduce((a, f) => a + size(f), 0) / 1e6).toFixed(1)} MB`);
