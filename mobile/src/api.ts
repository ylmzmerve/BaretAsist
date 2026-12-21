import { Platform } from 'react-native';
import type { HealthResponse, PickedImage, PredictResponse } from './types';

// Telefonun erişebileceği backend adresi. .env dosyasında EXPO_PUBLIC_API_URL ile
// ya da uygulamanın ana ekranındaki "Sunucu" alanından değiştirilebilir.
// Web sürümü backend tarafından sunuluyorsa (http://<IP>:8000/app/) varsayılan adres sayfanın kendi adresidir.
const webOrigin =
  Platform.OS === 'web' && typeof window !== 'undefined' && /^https?:$/.test(window.location.protocol)
    ? window.location.origin
    : null;
export const DEFAULT_API_URL = process.env.EXPO_PUBLIC_API_URL ?? webOrigin ?? 'http://192.168.1.100:8000';

/** Sayfa bir BaretAsist backend'i tarafından sunuluyorsa onun adresini döndürür (yoksa null). */
export async function detectSameOriginServer(): Promise<string | null> {
  if (!webOrigin) return null;
  try {
    const h = await checkHealth(webOrigin);
    return h && h.model_loaded ? webOrigin : null;
  } catch {
    return null;
  }
}

const REQUEST_TIMEOUT_MS = 60_000;

export class ApiError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
  }
}

function normalize(url: string): string {
  return url.trim().replace(/\/+$/, '');
}

async function fetchWithTimeout(url: string, init: RequestInit = {}, timeoutMs = REQUEST_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (e: any) {
    if (e?.name === 'AbortError') {
      throw new ApiError('Sunucu zamanında yanıt vermedi. Bağlantınızı ve sunucu adresini kontrol edin.');
    }
    throw new ApiError(
      'Sunucuya ulaşılamadı. Telefon ile bilgisayar aynı Wi-Fi ağında mı ve sunucu adresi doğru mu?',
    );
  } finally {
    clearTimeout(timer);
  }
}

async function readError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === 'string') return body.detail;
    if (Array.isArray(body?.detail)) return body.detail.map((d: any) => d.msg).join(', ');
  } catch {
    /* gövde JSON değil */
  }
  return `Sunucu hatası (HTTP ${res.status})`;
}

export async function checkHealth(baseUrl: string): Promise<HealthResponse> {
  const res = await fetchWithTimeout(`${normalize(baseUrl)}/health`, {}, 8_000);
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  const body = await res.json().catch(() => null);
  if (!body || typeof body.model_loaded !== 'boolean') {
    throw new ApiError('Bu adreste bir BaretAsist sunucusu bulunamadı.');
  }
  return body;
}

export async function analyzeImage(baseUrl: string, image: PickedImage): Promise<PredictResponse> {
  const form = new FormData();
  if (Platform.OS === 'web') {
    // Web'de seçilen görselin uri'si blob/data URL'dir; dosyaya çevrilir.
    const blob = await (await fetch(image.uri)).blob();
    form.append('file', blob, image.fileName);
  } else {
    // React Native çok parçalı yükleme biçimi
    form.append('file', { uri: image.uri, name: image.fileName, type: image.mimeType } as any);
  }
  const res = await fetchWithTimeout(`${normalize(baseUrl)}/predict`, {
    method: 'POST',
    body: form,
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) throw new ApiError(await readError(res), res.status);
  return res.json();
}
