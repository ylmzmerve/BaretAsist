import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Image, StyleSheet, Text, View } from 'react-native';
import { analyzeImage } from '../api';
import { analyzeOnDevice } from '../ondevice';
import { Button, Header } from '../components/ui';
import { colors, radius, space } from '../theme';
import type { AnalysisMode, PickedImage, PredictResponse } from '../types';

export default function AnalyzeScreen({
  image, apiUrl, mode, onDone, onCancel,
}: {
  image: PickedImage;
  apiUrl: string;
  mode: AnalysisMode;
  onDone: (r: PredictResponse) => void;
  onCancel: () => void;
}) {
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [stage, setStage] = useState<{ text: string; fraction?: number } | null>(null);
  const alive = useRef(true);

  const run = useCallback(async () => {
    setError(null);
    setStage(null);
    try {
      const result = mode === 'device'
        ? await analyzeOnDevice(image, (text, fraction) => { if (alive.current) setStage({ text, fraction }); })
        : await analyzeImage(apiUrl, image);
      if (alive.current) onDone(result);
    } catch (e: any) {
      if (alive.current) setError(e?.message ?? 'Bilinmeyen hata');
    }
  }, [apiUrl, image, mode, onDone]);

  useEffect(() => {
    alive.current = true;
    run();
    return () => { alive.current = false; };
  }, [run, attempt]);

  return (
    <View style={{ flex: 1 }}>
      <Header title="Analiz" onBack={onCancel} />
      <View style={styles.body}>
        <View style={styles.preview}>
          <Image source={{ uri: image.uri }} style={StyleSheet.absoluteFill} resizeMode="contain" />
          {!error && <View style={styles.overlay} />}
        </View>
        {error ? (
          <View style={styles.errorBox}>
            <Text style={styles.errorTitle}>Analiz yapılamadı</Text>
            <Text style={styles.errorText}>{error}</Text>
            <View style={{ gap: space(2), marginTop: space(2) }}>
              <Button title="Tekrar Dene" onPress={() => setAttempt((n) => n + 1)} />
              <Button title="Geri Dön" variant="ghost" onPress={onCancel} />
            </View>
          </View>
        ) : (
          <View style={styles.loading}>
            <ActivityIndicator size="large" color={colors.brandDark} />
            <Text style={styles.loadingTitle}>
              {mode === 'device' && stage && stage.text !== 'Görsel analiz ediliyor'
                ? `${stage.text}${stage.fraction !== undefined ? ` %${Math.round(stage.fraction * 100)}` : ''}…`
                : 'Görsel analiz ediliyor…'}
            </Text>
            <Text style={styles.loadingText}>
              {mode === 'device'
                ? 'Model bu cihazda çalışıyor; görsel hiçbir yere gönderilmiyor. İlk analizde model (yaklaşık 17 MB) bir kez indirilir.'
                : 'Görsel sunucuya gönderildi, model tahmini bekleniyor.'}
            </Text>
          </View>
        )}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  body: { flex: 1, padding: space(5), gap: space(5) },
  preview: { flex: 1, borderRadius: radius.lg, overflow: 'hidden', backgroundColor: colors.neutralBg },
  overlay: { position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, backgroundColor: 'rgba(255,255,255,0.45)' },
  loading: { alignItems: 'center', gap: space(2), paddingBottom: space(6) },
  loadingTitle: { fontSize: 18, fontWeight: '700', color: colors.ink },
  loadingText: { fontSize: 14, color: colors.inkSoft, textAlign: 'center' },
  errorBox: { backgroundColor: colors.dangerBg, borderRadius: radius.md, padding: space(4) },
  errorTitle: { fontSize: 16, fontWeight: '700', color: colors.danger },
  errorText: { fontSize: 14, color: colors.ink, marginTop: space(1), lineHeight: 20 },
});
