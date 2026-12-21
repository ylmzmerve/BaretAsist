/*
 * Mobil uygulamanın GERÇEK API istemcisini (mobile/src/api.ts) Node.js'te çalıştırır.
 * api.ts, uygulamadaki TypeScript derleyicisiyle CommonJS'e çevrilir; yalnızca
 * 'react-native' modülü { Platform: { OS: 'web' } } ile taklit edilir (Node'da RN yok).
 *
 * Kullanım: node tests/mobile_api_client.cjs <sunucu-url> <çıktı-klasörü> <görsel1> [görsel2 ...]
 * Çıktı: her görsel için JSON satırı (stdout), kutulu görseller <çıktı-klasörü>'ne.
 */
const fs = require('fs');
const path = require('path');
const Module = require('module');

const ROOT = path.resolve(__dirname, '..');
const MOBILE = path.join(ROOT, 'mobile');
const ts = require(path.join(MOBILE, 'node_modules', 'typescript'));

function loadApi() {
  const file = path.join(MOBILE, 'src', 'api.ts');
  const out = ts.transpileModule(fs.readFileSync(file, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const origLoad = Module._load;
  Module._load = function (req, ...rest) {
    if (req === 'react-native') return { Platform: { OS: 'web' } };
    return origLoad.call(this, req, ...rest);
  };
  const m = new Module(file, module);
  m.filename = file;
  m.paths = Module._nodeModulePaths(path.dirname(file));
  m._compile(out, file);
  return m.exports;
}

async function main() {
  const [url, outDir, ...images] = process.argv.slice(2);
  const api = loadApi();
  fs.mkdirSync(outDir, { recursive: true });
  const report = { health: null, images: [], errors: {} };

  report.health = await api.checkHealth(url);

  for (const img of images) {
    const ext = path.extname(img).toLowerCase();
    const mime = ext === '.png' ? 'image/png' : 'image/jpeg';
    const dataUri = `data:${mime};base64,${fs.readFileSync(img).toString('base64')}`;
    const t0 = Date.now();
    const r = await api.analyzeImage(url, { uri: dataUri, width: 0, height: 0, mimeType: mime, fileName: path.basename(img) });
    const ms = Date.now() - t0;
    const outName = path.basename(img, ext) + '_mobil_istemci.jpg';
    fs.writeFileSync(path.join(outDir, outName), Buffer.from(r.annotated_image, 'base64'));
    const { annotated_image, ...rest } = r;
    report.images.push({ image: path.basename(img), round_trip_ms: ms, annotated_saved_as: outName,
      annotated_image_bytes: Buffer.from(annotated_image, 'base64').length, ...rest });
  }

  // Hata yolları: kullanıcıya gösterilecek mesajlar
  try {
    await api.analyzeImage(url, { uri: 'data:text/plain;base64,' + Buffer.from('merhaba').toString('base64'),
      width: 0, height: 0, mimeType: 'text/plain', fileName: 'notlar.txt' });
    report.errors.wrong_type = 'HATA: istisna fırlatılmadı';
  } catch (e) { report.errors.wrong_type = { status: e.status, message: e.message }; }
  try {
    await api.analyzeImage(url, { uri: 'data:image/jpeg;base64,' + Buffer.from('bozuk-veri-bozuk-veri').toString('base64'),
      width: 0, height: 0, mimeType: 'image/jpeg', fileName: 'bozuk.jpg' });
    report.errors.corrupt = 'HATA: istisna fırlatılmadı';
  } catch (e) { report.errors.corrupt = { status: e.status, message: e.message }; }
  try {
    await api.checkHealth('http://127.0.0.1:9');   // kapalı port: sunucuya ulaşılamıyor senaryosu
    report.errors.unreachable = 'HATA: istisna fırlatılmadı';
  } catch (e) { report.errors.unreachable = { message: e.message }; }

  process.stdout.write(JSON.stringify(report, null, 2));
}

main().catch((e) => { console.error(e); process.exit(1); });
