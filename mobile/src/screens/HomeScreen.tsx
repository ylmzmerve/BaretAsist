import React, { useState } from 'react';
import { Image, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import { checkHealth } from '../api';
import { Button, Card, Logo } from '../components/ui';
import { colors, radius, space } from '../theme';
import { onDeviceSupported } from '../ondevice';
import type { AnalysisMode, PickedImage } from '../types';

type Conn = { state: 'idle' | 'checking' | 'ok' | 'error'; message?: string };

export default function HomeScreen({
  image, apiUrl, mode, onModeChange, onApiUrlChange, onSelect, onAnalyze,
}: {
  image: PickedImage | null;
  apiUrl: string;
  mode: AnalysisMode;
  onModeChange: (m: AnalysisMode) => void;
  onApiUrlChange: (v: string) => void;
  onSelect: () => void;
  onAnalyze: () => void;
}) {
  const [conn, setConn] = useState<Conn>({ state: 'idle' });

  const testConnection = async () => {
    setConn({ state: 'checking' });
    try {
      const h = await checkHealth(apiUrl);
      setConn(h.model_loaded
        ? { state: 'ok', message: 'Bağlantı başarılı, model hazır.' }
        : { state: 'error', message: `Sunucu açık ama model yüklenmemiş: ${h.detail ?? ''}` });
    } catch (e: any) {
      setConn({ state: 'error', message: e.message });
    }
  };

  return (
    <ScrollView contentContainerStyle={styles.container} keyboardShouldPersistTaps="handled">
      <View style={styles.hero}>
        <Logo size={64} />
        <Text style={styles.title}>BaretAsist</Text>
        <Text style={styles.subtitle}>İş Güvenliği Baret Tespiti</Text>
        <Text style={styles.desc}>
          Şantiye veya sahadan bir fotoğraf seçin ya da kamerayla çekin. Yapay zekâ modeli (YOLOv8n) görüntüdeki her kişinin
          başını bulur ve baret takıp takmadığını belirler.
        </Text>
      </View>

      <Card style={{ gap: space(3) }}>
        {image ? (
          <View style={styles.selectedRow}>
            <Image source={{ uri: image.uri }} style={styles.thumb} />
            <View style={{ flex: 1 }}>
              <Text style={styles.selectedTitle}>Görsel seçildi</Text>
              <Text style={styles.selectedMeta} numberOfLines={1}>{image.fileName}</Text>
              <Text style={styles.selectedMeta}>{image.width} × {image.height} px</Text>
            </View>
          </View>
        ) : (
          <Text style={styles.hint}>Henüz görsel seçilmedi.</Text>
        )}
        <Button title={image ? 'Görseli Değiştir' : 'Görsel Seç'} variant="secondary" onPress={onSelect} />
        <Button title="Analizi Başlat" onPress={onAnalyze} disabled={!image} />
      </Card>

      {onDeviceSupported ? (
        <Card style={{ gap: space(2) }}>
          <Text style={styles.label}>Analiz nerede yapılsın?</Text>
          <View style={styles.segment} accessibilityRole="radiogroup">
            {([['device', 'Bu cihazda'], ['server', 'Sunucuda']] as const).map(([m, label]) => (
              <Pressable
                key={m}
                accessibilityRole="radio"
                accessibilityState={{ selected: mode === m }}
                onPress={() => onModeChange(m)}
                style={[styles.segItem, mode === m && styles.segActive]}
              >
                <Text style={[styles.segText, mode === m && styles.segTextActive]}>{label}</Text>
              </Pressable>
            ))}
          </View>
          <Text style={styles.modeHint}>
            {mode === 'device'
              ? 'Model telefonun kendisinde çalışır; sunucu ve internet gerekmez (ilk açılışta model bir kez indirilir).'
              : 'Görsel, aşağıdaki adresteki FastAPI sunucusuna gönderilir.'}
          </Text>
        </Card>
      ) : null}

      {mode === 'server' ? (
      <Card style={{ gap: space(2) }}>
        <Text style={styles.label}>Sunucu adresi</Text>
        <TextInput
          value={apiUrl}
          onChangeText={(v) => { onApiUrlChange(v); setConn({ state: 'idle' }); }}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
          placeholder="http://192.168.1.100:8000"
          style={styles.input}
        />
        <Button title="Bağlantıyı Test Et" variant="ghost" onPress={testConnection} loading={conn.state === 'checking'} />
        {conn.message ? (
          <Text style={[styles.connMsg, { color: conn.state === 'ok' ? colors.helmet : colors.danger }]}>{conn.message}</Text>
        ) : null}
      </Card>
      ) : null}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { padding: space(5), gap: space(4) },
  hero: { alignItems: 'center', paddingVertical: space(4), gap: space(1) },
  title: { fontSize: 32, fontWeight: '800', color: colors.ink, marginTop: space(3), letterSpacing: -0.5 },
  subtitle: { fontSize: 15, fontWeight: '600', color: colors.brandDark },
  desc: { fontSize: 15, color: colors.inkSoft, textAlign: 'center', lineHeight: 22, marginTop: space(2) },
  selectedRow: { flexDirection: 'row', gap: space(3), alignItems: 'center' },
  thumb: { width: 72, height: 72, borderRadius: radius.sm, backgroundColor: colors.neutralBg },
  selectedTitle: { fontSize: 15, fontWeight: '700', color: colors.ink },
  selectedMeta: { fontSize: 13, color: colors.inkSoft },
  hint: { fontSize: 14, color: colors.inkSoft, textAlign: 'center' },
  label: { fontSize: 13, fontWeight: '600', color: colors.inkSoft },
  input: { height: 46, borderWidth: 1, borderColor: colors.line, borderRadius: radius.sm, paddingHorizontal: space(3), fontSize: 15, color: colors.ink, backgroundColor: colors.bg },
  connMsg: { fontSize: 13, textAlign: 'center' },
  segment: { flexDirection: 'row', backgroundColor: colors.neutralBg, borderRadius: radius.sm, padding: 4, gap: 4 },
  segItem: { flex: 1, height: 44, borderRadius: radius.sm - 2, alignItems: 'center', justifyContent: 'center' },
  segActive: { backgroundColor: colors.surface, shadowColor: '#000', shadowOpacity: 0.08, shadowRadius: 4, shadowOffset: { width: 0, height: 1 }, elevation: 1 },
  segText: { fontSize: 15, fontWeight: '600', color: colors.inkSoft },
  segTextActive: { color: colors.ink },
  modeHint: { fontSize: 13, color: colors.inkSoft, lineHeight: 19 },
});
