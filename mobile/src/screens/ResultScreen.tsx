import React from 'react';
import { Image, ScrollView, StyleSheet, Text, View } from 'react-native';
import { Button, Card, Header, Legend, StatCard } from '../components/ui';
import { colors, radius, space } from '../theme';
import type { PredictResponse } from '../types';

const STATUS = {
  safe: { text: 'Tüm kişiler baret takıyor', bg: colors.successBg, fg: colors.helmet },
  violation: { text: 'Baret takmayan kişi tespit edildi', bg: colors.dangerBg, fg: colors.danger },
  needs_check: { text: 'Emin olunamayan kişi var, kontrol edin', bg: colors.warnBg, fg: colors.uncertain },
  no_person: { text: 'Görselde kişi tespit edilmedi', bg: colors.neutralBg, fg: colors.inkSoft },
} as const;

export default function ResultScreen({ result, onNew }: { result: PredictResponse; onNew: () => void }) {
  const s = STATUS[result.safety_status];
  const ratio = result.image_width / Math.max(1, result.image_height);
  return (
    <View style={{ flex: 1 }}>
      <Header title="Sonuç" onBack={onNew} />
      <ScrollView contentContainerStyle={styles.container}>
        <View style={[styles.banner, { backgroundColor: s.bg }]}>
          <Text style={[styles.bannerText, { color: s.fg }]}>{s.text}</Text>
        </View>

        <Image
          source={{ uri: `data:image/jpeg;base64,${result.annotated_image}` }}
          style={[styles.image, { aspectRatio: ratio }]}
          resizeMode="contain"
          accessibilityLabel="Kutuları çizilmiş analiz görseli"
        />

        <Card><Legend showUncertain={result.uncertain > 0} /></Card>

        <View style={styles.row}>
          <StatCard label="Toplam kişi" value={String(result.total_heads)} />
          <StatCard label="Baretli" value={String(result.with_helmet)} color={colors.helmet} />
          <StatCard label="Baretsiz" value={String(result.without_helmet)} color={colors.head} />
        </View>
        <View style={styles.row}>
          {result.uncertain > 0 ? (
            <StatCard label="Kontrol edin" value={String(result.uncertain)} color={colors.uncertain} />
          ) : null}
          <StatCard
            label="Baret uyum oranı"
            value={result.compliance_rate === null ? '—' : `%${String(result.compliance_rate).replace('.', ',')}`}
            color={result.compliance_rate === null ? undefined : result.compliance_rate === 100 ? colors.helmet : colors.head}
          />
          <StatCard label="Tahmin süresi" value={`${Math.round(result.inference_ms)} ms`} />
        </View>

        <Text style={styles.note}>
          Sonuçlar yapay zekâ tahminidir; uzak, küçük veya kısmen görünen başlarda hata olabilir.
        </Text>

        <Button title="Yeni Görsel Analiz Et" onPress={onNew} />
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { padding: space(5), gap: space(4), paddingBottom: space(10) },
  banner: { borderRadius: radius.md, paddingVertical: space(3), paddingHorizontal: space(4) },
  bannerText: { fontSize: 16, fontWeight: '700', textAlign: 'center' },
  image: { width: '100%', borderRadius: radius.md, backgroundColor: colors.neutralBg },
  row: { flexDirection: 'row', gap: space(3) },
  note: { fontSize: 12, color: colors.inkSoft, textAlign: 'center', lineHeight: 18 },
});
