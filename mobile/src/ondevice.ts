/*
 * Expo Go (iOS/Android yerel uygulama) sürümünde cihaz üzerinde çıkarım yoktur:
 * Expo Go'ya yerel ONNX/TFLite modülü eklenemez. Bu platformlarda analiz sunucuda yapılır.
 * Web/PWA sürümü için gerçek uygulama: ondevice.web.ts (Metro platform uzantısına göre seçer).
 */
import type { PickedImage, PredictResponse } from './types';

export const onDeviceSupported = false;

export async function analyzeOnDevice(
  _image: PickedImage,
  _onProgress?: (stage: string, fraction?: number) => void,
): Promise<PredictResponse> {
  throw new Error('Cihaz üzerinde analiz bu sürümde desteklenmiyor; sunucu modunu kullanın.');
}
