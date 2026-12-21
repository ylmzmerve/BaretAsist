export type DetectionClass = 'helmet' | 'head';

export interface Detection {
  class: DetectionClass;
  label_tr: string;
  confidence: number;
  bbox: [number, number, number, number];
  /** düşük güvenli "baretli" tespit: güvenli sayılmaz, "Kontrol edin" */
  uncertain: boolean;
}

export interface PredictResponse {
  total_heads: number;
  with_helmet: number;
  without_helmet: number;
  uncertain: number;
  compliance_rate: number | null;
  safety_status: 'safe' | 'violation' | 'needs_check' | 'no_person';
  image_width: number;
  image_height: number;
  inference_ms: number;
  detections: Detection[];
  annotated_image: string; // base64 JPEG
}

export interface HealthResponse {
  status: 'ok' | 'model_not_loaded';
  model_loaded: boolean;
  classes: string[];
  detail?: string | null;
}

export interface PickedImage {
  uri: string;
  width: number;
  height: number;
  mimeType: string;
  fileName: string;
}

/** server: görsel FastAPI sunucusunda analiz edilir · device: model bu cihazın tarayıcısında çalışır (çevrimdışı) */
export type AnalysisMode = 'server' | 'device';
