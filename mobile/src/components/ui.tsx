import React from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View, ViewStyle } from 'react-native';
import { colors, radius, space } from '../theme';

export function Button({
  title, onPress, variant = 'primary', disabled, loading, style,
}: {
  title: string;
  onPress: () => void;
  variant?: 'primary' | 'secondary' | 'ghost';
  disabled?: boolean;
  loading?: boolean;
  style?: ViewStyle;
}) {
  const v = styles[variant];
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      disabled={disabled || loading}
      style={({ pressed }) => [styles.btn, v, (disabled || loading) && styles.disabled, pressed && styles.pressed, style]}
    >
      {loading ? (
        <ActivityIndicator color={variant === 'primary' ? colors.ink : colors.slate} />
      ) : (
        <Text style={[styles.btnText, variant !== 'primary' && styles.btnTextAlt]}>{title}</Text>
      )}
    </Pressable>
  );
}

/** Basit baret logosu (görsel dosyasına ihtiyaç duymadan) */
export function Logo({ size = 56 }: { size?: number }) {
  return (
    <View style={{ width: size, height: size, borderRadius: size / 4, backgroundColor: colors.slate, alignItems: 'center', justifyContent: 'center' }}>
      <View style={{ alignItems: 'center', marginTop: size * 0.08 }}>
        <View style={{ width: size * 0.56, height: size * 0.3, backgroundColor: colors.brand, borderTopLeftRadius: size * 0.3, borderTopRightRadius: size * 0.3 }} />
        <View style={{ width: size * 0.72, height: size * 0.08, backgroundColor: colors.brand, borderRadius: size * 0.04 }} />
      </View>
    </View>
  );
}

export function Card({ children, style }: { children: React.ReactNode; style?: ViewStyle }) {
  return <View style={[styles.card, style]}>{children}</View>;
}

export function StatCard({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <View style={styles.stat}>
      <Text style={[styles.statValue, color ? { color } : null]}>{value}</Text>
      <Text style={styles.statLabel}>{label}</Text>
    </View>
  );
}

export function Legend({ showUncertain = false }: { showUncertain?: boolean }) {
  return (
    <View style={styles.legend} accessibilityLabel="Renk açıklaması">
      <View style={styles.legendItem}>
        <View style={[styles.swatch, { borderColor: colors.helmet }]} />
        <Text style={styles.legendText}><Text style={{ fontWeight: '700', color: colors.helmet }}>Yeşil kutu:</Text> baret takan kişi</Text>
      </View>
      <View style={styles.legendItem}>
        <View style={[styles.swatch, { borderColor: colors.head }]} />
        <Text style={styles.legendText}><Text style={{ fontWeight: '700', color: colors.head }}>Kırmızı kutu:</Text> baret takmayan kişi</Text>
      </View>
      {showUncertain ? (
        <View style={styles.legendItem}>
          <View style={[styles.swatch, { borderColor: colors.uncertain }]} />
          <Text style={styles.legendText}><Text style={{ fontWeight: '700', color: colors.uncertain }}>Turuncu kutu:</Text> model emin değil, kontrol edin</Text>
        </View>
      ) : null}
    </View>
  );
}

export function Header({ title, onBack }: { title: string; onBack?: () => void }) {
  return (
    <View style={styles.header}>
      {onBack ? (
        <Pressable onPress={onBack} hitSlop={12} accessibilityRole="button" accessibilityLabel="Geri">
          <Text style={styles.back}>‹ Geri</Text>
        </Pressable>
      ) : <View style={{ width: 52 }} />}
      <Text style={styles.headerTitle}>{title}</Text>
      <View style={{ width: 52 }} />
    </View>
  );
}

const styles = StyleSheet.create({
  btn: { height: 52, borderRadius: radius.md, alignItems: 'center', justifyContent: 'center', paddingHorizontal: space(5) },
  primary: { backgroundColor: colors.brand },
  secondary: { backgroundColor: colors.surface, borderWidth: 1.5, borderColor: colors.slate },
  ghost: { backgroundColor: 'transparent' },
  disabled: { opacity: 0.45 },
  pressed: { transform: [{ scale: 0.98 }], opacity: 0.9 },
  btnText: { fontSize: 16, fontWeight: '700', color: colors.ink },
  btnTextAlt: { color: colors.slate },
  card: { backgroundColor: colors.surface, borderRadius: radius.lg, padding: space(4), borderWidth: 1, borderColor: colors.line },
  stat: { flex: 1, backgroundColor: colors.surface, borderRadius: radius.md, paddingVertical: space(3), alignItems: 'center', borderWidth: 1, borderColor: colors.line },
  statValue: { fontSize: 26, fontWeight: '800', color: colors.ink },
  statLabel: { fontSize: 12, color: colors.inkSoft, marginTop: 2, textAlign: 'center' },
  legend: { gap: space(2) },
  legendItem: { flexDirection: 'row', alignItems: 'center', gap: space(2) },
  swatch: { width: 22, height: 16, borderWidth: 3, borderRadius: 3 },
  legendText: { fontSize: 14, color: colors.ink },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: space(4), paddingVertical: space(3) },
  headerTitle: { fontSize: 17, fontWeight: '700', color: colors.ink },
  back: { fontSize: 16, color: colors.slate, fontWeight: '600', width: 52 },
});
