import { StatusBar } from 'expo-status-bar';
import React, { useCallback, useEffect, useState } from 'react';
import { BackHandler, StyleSheet } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { DEFAULT_API_URL, detectSameOriginServer } from './src/api';
import { onDeviceSupported } from './src/ondevice';
import AnalyzeScreen from './src/screens/AnalyzeScreen';
import HomeScreen from './src/screens/HomeScreen';
import ResultScreen from './src/screens/ResultScreen';
import SelectScreen from './src/screens/SelectScreen';
import { colors } from './src/theme';
import type { AnalysisMode, PickedImage, PredictResponse } from './src/types';

// Dört ekranlı basit akış: Ana → Görsel Seç → Analiz → Sonuç.
// Doğrusal bir akış olduğu için ayrı bir navigasyon kütüphanesi eklenmedi.
type Screen = 'home' | 'select' | 'analyze' | 'result';

export default function App() {
  const [screen, setScreen] = useState<Screen>('home');
  const [image, setImage] = useState<PickedImage | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [apiUrl, setApiUrl] = useState(DEFAULT_API_URL);
  // Web/PWA sürümünde varsayılan: model cihazda; Expo Go'da: sunucu
  const [mode, setMode] = useState<AnalysisMode>(onDeviceSupported ? 'device' : 'server');

  // Web sürümü bir BaretAsist sunucusundan açıldıysa (http://<IP>:8000) sunucu moduna otomatik geç
  useEffect(() => {
    let cancelled = false;
    if (onDeviceSupported) {
      detectSameOriginServer().then((url) => {
        if (url && !cancelled) { setApiUrl(url); setMode('server'); }
      });
    }
    return () => { cancelled = true; };
  }, []);

  const goHome = useCallback(() => setScreen('home'), []);
  const startNew = useCallback(() => { setResult(null); setImage(null); setScreen('home'); }, []);
  const onDone = useCallback((r: PredictResponse) => { setResult(r); setScreen('result'); }, []);

  // Android geri tuşu: ana ekrana dön
  useEffect(() => {
    const sub = BackHandler.addEventListener('hardwareBackPress', () => {
      if (screen === 'home') return false;
      if (screen === 'result') startNew(); else goHome();
      return true;
    });
    return () => sub.remove();
  }, [screen, goHome, startNew]);

  return (
    <SafeAreaProvider>
      <SafeAreaView style={styles.root}>
        <StatusBar style="dark" />
        {screen === 'home' && (
          <HomeScreen
            image={image}
            apiUrl={apiUrl}
            mode={mode}
            onModeChange={setMode}
            onApiUrlChange={setApiUrl}
            onSelect={() => setScreen('select')}
            onAnalyze={() => image && setScreen('analyze')}
          />
        )}
        {screen === 'select' && (
          <SelectScreen
            initial={image}
            onBack={goHome}
            onConfirm={(img, analyzeNow) => { setImage(img); setScreen(analyzeNow ? 'analyze' : 'home'); }}
          />
        )}
        {screen === 'analyze' && image && (
          <AnalyzeScreen image={image} apiUrl={apiUrl} mode={mode} onDone={onDone} onCancel={goHome} />
        )}
        {screen === 'result' && result && <ResultScreen result={result} onNew={startNew} />}
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.bg },
});
