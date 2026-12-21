import * as ImagePicker from 'expo-image-picker';
import React, { useState } from 'react';
import { Image, StyleSheet, Text, View } from 'react-native';
import { Button, Header } from '../components/ui';
import { colors, radius, space } from '../theme';
import type { PickedImage } from '../types';

function guessMime(uri: string, fallback?: string | null) {
  if (fallback) return fallback;
  const ext = uri.split('?')[0].split('.').pop()?.toLowerCase();
  return ext === 'png' ? 'image/png' : ext === 'webp' ? 'image/webp' : 'image/jpeg';
}

export default function SelectScreen({
  initial, onBack, onConfirm,
}: {
  initial: PickedImage | null;
  onBack: () => void;
  onConfirm: (img: PickedImage, analyzeNow: boolean) => void;
}) {
  const [image, setImage] = useState<PickedImage | null>(initial);
  const [error, setError] = useState<string | null>(null);

  const pick = async (source: 'gallery' | 'camera') => {
    setError(null);
    try {
      const perm = source === 'camera'
        ? await ImagePicker.requestCameraPermissionsAsync()
        : await ImagePicker.requestMediaLibraryPermissionsAsync();
      if (!perm.granted) {
        setError(source === 'camera'
          ? 'Kamera izni verilmedi. Telefon ayarlarından BaretAsist için kamera iznini açıp tekrar deneyin.'
          : 'Galeriye erişim izni verilmedi. Telefon ayarlarından izin verip tekrar deneyin.');
        return;
      }
      const options: ImagePicker.ImagePickerOptions = { mediaTypes: ['images'], quality: 0.9 };
      const result = source === 'camera'
        ? await ImagePicker.launchCameraAsync(options)
        : await ImagePicker.launchImageLibraryAsync(options);
      if (result.canceled || !result.assets?.length) return;
      const a = result.assets[0];
      const mimeType = guessMime(a.uri, a.mimeType);
      const ext = mimeType.split('/')[1] === 'jpeg' ? 'jpg' : mimeType.split('/')[1];
      setImage({
        uri: a.uri,
        width: a.width,
        height: a.height,
        mimeType,
        fileName: a.fileName ?? `gorsel.${ext}`,
      });
    } catch (e: any) {
      setError(source === 'camera'
        ? `Kamera açılamadı: ${e?.message ?? e}`
        : `Görsel seçilemedi: ${e?.message ?? e}`);
    }
  };

  return (
    <View style={{ flex: 1 }}>
      <Header title="Görsel Seç" onBack={onBack} />
      <View style={styles.body}>
        <View style={styles.preview}>
          {image ? (
            <Image source={{ uri: image.uri }} style={StyleSheet.absoluteFill} resizeMode="contain" />
          ) : (
            <Text style={styles.empty}>Galeriden bir şantiye/saha fotoğrafı seçin ya da kamerayla çekin.{'\n'}Kişilerin başları net görünmeli; çok uzaktan çekilen fotoğraflarda küçük başlar kaçırılabilir.</Text>
          )}
        </View>
        {error ? <Text style={styles.error}>{error}</Text> : null}
        <View style={{ gap: space(3) }}>
          <View style={styles.row}>
            <Button title="Galeriden Seç" variant="secondary" onPress={() => pick('gallery')} style={{ flex: 1 }} />
            <Button title="Kamerayla Çek" variant="secondary" onPress={() => pick('camera')} style={{ flex: 1 }} />
          </View>
          <Button title="Bu Görselle Analiz Et" onPress={() => image && onConfirm(image, true)} disabled={!image} />
          <Button title="Seçimi Kaydet ve Ana Ekrana Dön" variant="ghost" onPress={() => image && onConfirm(image, false)} disabled={!image} />
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  body: { flex: 1, padding: space(5), gap: space(4) },
  preview: { flex: 1, borderRadius: radius.lg, backgroundColor: colors.neutralBg, overflow: 'hidden', alignItems: 'center', justifyContent: 'center', borderWidth: 1, borderColor: colors.line },
  empty: { color: colors.inkSoft, textAlign: 'center', fontSize: 15, lineHeight: 22, padding: space(6) },
  error: { color: colors.danger, textAlign: 'center' },
  row: { flexDirection: 'row', gap: space(3) },
});
