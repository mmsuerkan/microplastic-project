# Düzeltilmiş trajectory verisiyle v30 zinciri (12 Aralık 2026)

## Ne yapıldı
1. Paketle gelen v30 zinciri hiç değiştirilmeden yeniden çalıştırıldı (`baseline_rerun/`).
   - 3D sayıları birebir aynı çıktı: snapshot, smoothed, Tablo 1–2, KW testleri.
   - ML sayıları kütüphane sürümü yüzünden en fazla ±0.01 farklı (örneğin 3D Enhanced 0.867 → 0.859).
2. Zincirin başı `analysis_3d/results_3d.csv`. Bu dosyayı üreten kodda iki düzeltme yapıldı ve zincir üç varyantla baştan çalıştırıldı.
   - **per_track:** Sadece veri düzeltmesi.
     - `pair_finder` artık kategoriye göre eşleştiriyor (6/9 mm reçine karışıklığı giderildi).
     - Videoyla uyuşmayan tracking dosyaları atlanıyor (`verification/trajectory_qc/excluded_tracks.csv`, 57 dosya).
     - Ölçek eskisi gibi: her takibin kendi düşey açıklığı = 28.5 cm.
   - **fixed:** per_track + her kamera düzeni (tarih + görüş) için tek ölçek. Kameralar işaretli 28.5 cm penceresinde mutlak yüksekliğe göre hizalanıyor.
   - **short_only:** per_track + sabit ölçek yalnızca bir kameranın açıklığı referansın %90'ından kısaysa.
3. Hangi varyantın makaleye gireceği yazarların kararı.
   - Önerim **fixed**. Aynı düşüşte MAK ve ANG hızları en iyi bu varyantta uyuşuyor.
   - Bağımsız zaman ölçümüne (28.5 cm / video süresi) en yakın sonucu da fixed veriyor: medyan oran 1.043, makaledeki 1.053.
   - Örnek: ABS HC-2 FIRST 23.10.2024 makalede 7.91 cm/s. Zaman ölçümü 3.13 cm/s veriyor, fixed 3.87 cm/s veriyor.

## Ölçek referansı
- Videolar işaretten işarete kesildiği için, süresi video süresine eşit olan (±%3) takipler 28.5 cm'nin tamamını kapsıyor.
- Her kamera düzeni için referans açıklık, bu tam takiplerin açıklıklarının medyanı (`analysis_3d/scale_reference.csv`).
- 7 düzende bu türden yeterince takip yok. Bunlarda bütün takiplerin medyanı kullanıldı (`fallback=True`).

## Satır değişiklikleri (`trajectory_table.csv`, `note` sütunu)

| Değişiklik | Kayıt |
|---|---|
| Çıkarılan, başka deneyin kopyası olan dosya | 13 |
| Çıkarılan, kendi videosuyla uyuşmayan dosya (HC-41 THIRD) | 1 |
| Çıkarılan, 6/9 mm karışık eşleşme | 2 |
| Doğru boyutla yeniden eşleşen | 3 |
| Eklenen; doğru eşleşme, eski anahtar çakışması yüzünden görünmüyordu | 11 |
| Eklenen; yalnızca fixed'te, eski yöntemde sayısal hata ("SVD did not converge") | 5 |

`selftest_MAK` ve `selftest_ANG` sütunları, her dosyadaki noktaların kendi videosunda 3 px içinde hareketli bir nesneye düşen oranını gösteriyor.
- Rastgele eşleşmelerde bu oran en fazla 0.157.
- 0.3'ün altındaki kayıtlar soluk PLA/reçine parçacıkları. Bunlar dedektörün göremediği kayıtlar olduğu için "doğrulanamadı" olarak işaretlendi, çıkarılmadı.

## Ana sonuçlar

| | v30 (makale) | per_track | fixed | short_only |
|---|---|---|---|---|
| kayıt / parçacık | 293 / 161 | 288 / 162 | 293 / 163 | 289 / 163 |
| en yüksek w (cm/s) | 26.8 (C-5 9 mm FIRST) | 26.8 | 18.0 (C-3 9 mm FIRST) | 18.8 |
| w, tüm parçacıklar | 9.31 ± 3.53 | 9.28 ± 3.60 | 9.01 ± 3.27 | 9.00 ± 3.30 |
| V/w ortalama | 0.33 | 0.33 | 0.33 | 0.33 |
| V/w ≥ 1 olan kayıt | 1 | 1 | 0 | 0 |
| disk φ | 23.5 | 21.2 | 22.0 | 21.2 |
| kama δ* | 10.6 | 10.3 | 9.0 | 9.3 |
| KW p, w | 1.8e-10 | 3.7e-11 | 4.9e-11 | 2.5e-11 |
| KW p, δ* | 2.1e-4 | 7.0e-3 | 4.7e-3 | 1.0e-2 |
| KW p, φ | 2.5e-6 | 1.2e-6 | 4.1e-7 | 8.4e-7 |
| **MWU δ*, disk ile diğerleri** | **2.6e-3** | **0.064** | **0.029** | **0.071** |
| MWU φ, disk ile diğerleri | 4.1e-8 | 1.4e-8 | 6.6e-9 | 1.4e-8 |
| φ–δ* r (parçacık) | −0.178 (p 0.024) | −0.152 (p 0.054) | −0.180 (p 0.022) | −0.157 (p 0.046) |
| 3D Enhanced ML CV R² | 0.859 (yeniden koşu) | 0.782 | 0.788 | 0.790 |
| Ana ML (240): R² / LOBO | 0.909 / 0.693 | değişmedi | değişmedi | değişmedi |
| S3 drag GM (Δρ ≥ 0) | 1.34 | | 1.41 | |

**Ayakta kalanlar:**
- Şekil sıralamaları.
- w, φ, V ve Re için KW testleri.
- Diskin φ'si en yüksek ve bu fark güçlü.
- V/w ≈ 0.33.
- 3D özellikler ML'i iyileştirmiyor; fark artık daha da belirgin.

**Dikkat edilmesi gerekenler:**
- "Diskin δ*'ı diğer şekillerden düşük" bulgusu (MWU) zayıfladı.
  - per_track'te p = 0.064, short_only'de p = 0.071, fixed'te p = 0.029.
  - Bu bulgu metinde geçiyorsa yumuşatılmalı.
- φ–δ* korelasyonu parçacık düzeyinde sınırda. per_track'te p = 0.054 çıkıyor.
- En yüksek hız değişiyor: Özet'teki ve Methods'taki pozlama/bulanıklık hesabındaki 26.8 cm/s yerine 18.0 cm/s yazılmalı (fixed).

## Ayrıca: Excel sürelerinde tutarsızlık (ana ML'i etkiliyor olabilir)
- Ana ML hedefi `w_corr`, zaman ölçümünden hesaplanan hızların ortalaması: 28.5 cm / video süresi.
- Aynı düşüşte MAK ve ANG için bu hızların oranı tarihlere göre şöyle:

| Tarih | MAK/ANG oranı |
|---|---|
| 11.01.2025 | 0.59 |
| 01.11.23 | 0.67 |
| Diğer tarihler | ~0.97 |

- 11.01.2025'te MAK videoları işaretli bölümden uzun görünüyor: takipler 28.5 cm'yi geçiyor, süre ~1.7 kat.
- O gün tamamen reçine çekilmiş. Bu reçine parçacıklarının hedef hızı yaklaşık %20 düşük olabilir.
- Bu, trajectory düzeltmelerinden bağımsız bir konu ve kontrol edilmesi gerekiyor.

## Çalıştırma
```
CAL_MODE=fixed python analysis_3d/batch_3d_analysis.py     # results_3d.csv
cd paper_analysis && CAL_MODE=fixed bash run_chain.sh        # bütün v30 çıktıları
python compare_runs.py <eski_dizin> <yeni_dizin>            # eski -> yeni
```
`run_chain.sh`'ı çalıştırmadan önce `~/microplastic-project-corrected` bu repoyu göstermeli. CAL_MODE verilmezse eski davranış (per_track) kullanılır.
