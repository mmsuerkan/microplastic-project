# Düzeltilmiş trajectory verisiyle v30 zinciri (12 Aralık 2026)

## Ne yapıldı
1. Gönderilen v30 zinciri olduğu gibi yeniden çalıştırıldı (`baseline_rerun/`).
   - 3D sayıları (snapshot, smoothed, Tablo 1–2, KW testleri) birebir aynı çıktı.
   - ML sayıları kütüphane sürümünden dolayı ±0.01 içinde kaldı.
   - Böylece aşağıdaki farklar ortamdan değil, düzeltmelerden geliyor.
2. Zincirin başlangıcı `analysis_3d/results_3d.csv`. Bu dosyayı üreten kodda yapılan düzeltmelerden sonra zincir iki varyantla baştan çalıştırıldı:
   - **per_track** (yalnızca veri düzeltmesi):
     - `pair_finder` kategoriye göre eşleştiriyor; 6/9 mm reçine karışıklığı giderildi.
     - Yanlış olduğu kanıtlanmış tracking dosyaları atlanıyor (`verification/trajectory_qc/excluded_tracks.csv`, 55 dosya):
       - 54 dosya başka bir deneyin bayt-bayt kopyası; video testi bu dosyaları o deneye atıyor.
       - 1 dosya (HC-41 THIRD) videodaki parçacık yolundan uzakta ve hiçbir şeyle eşleşmiyor.
     - Ölçek eskisi gibi: her takibin kendi düşey açıklığı 28.5 cm sayılıyor.
   - **fixed** (önerilen): per_track'teki düzeltmelere ek olarak:
     - Her kamera düzeni (tarih + görüş) için tek bir piksel ölçeği kullanılıyor.
     - İki kamera, işaretli 28.5 cm penceresinde mutlak yüksekliğe göre hizalanıyor.
3. "Yalnızca kısa takiplere sabit ölçek" varyantı denendi ve bırakıldı, çünkü tek yönlü kalıyor:
   - v30'da yalnızca kısa takipler yok. İşaretli bölümün dışına taşan **uzun** takipler de var: 19 kayıt, çoğu 11.01.2025 MAK'ta, yani reçine diskler.
   - Bu kayıtlarda w ve yatay hareket olduğundan düşük çıkıyor. Örnek: D-6 9 mm FIRST, eski 4.84 cm/s, fixed'te 5.91 cm/s.
   - Kısa takipler ise (46 kayıt) hızı şişiriyor. Örnek: C-5 9 mm FIRST, 26.8 → 17.5 cm/s.
   - Sabit ölçek iki yönü birden düzeltiyor.

## fixed'in daha doğru olduğuna dair bağımsız kontroller
- **MAK ile ANG uyumu:** Aynı düşüşün iki kamerada ölçülen hızları sabit ölçekle en iyi uyuşuyor. 11.01.2025'te MAK/ANG medyanı kendi-ölçekle 0.79, sabit ölçekle 0.98.
- **Zaman ölçümüyle karşılaştırma** (28.5 cm / video süresi): w'nin bu ölçüme oranı fixed'te 1.043, v30'da 1.053.
- **Örnek:** ABS HC-2 FIRST 23.10.2024: v30'da 7.91 cm/s, zaman ölçümü 3.13 cm/s, fixed 3.87 cm/s.

## Ölçek referansı (`analysis_3d/scale_reference.csv`)
- Videolar işaretten işarete kesilmiş. Süresi video süresine eşit olan (±%3) takipler bu yüzden 28.5 cm'nin tamamını kapsıyor.
- Referans açıklık, bu takiplerin açıklıklarının medyanı.
- 7 kamera düzeninde yeterli sayıda böyle takip yok. Bu düzenlerde bütün takiplerin medyanı kullanıldı (`scale_fallback_*` sütunu).
- Hariç tutulan dosyalar çıkarılınca referanslar en fazla %0.3 değişiyor.

## Satır değişiklikleri (`trajectory_table.csv`, `note` sütunu)

| Değişiklik | Kayıt |
|---|---|
| Çıkarıldı: başka deneyin kopyası | 13 |
| Çıkarıldı: kendi videosuyla uyuşmuyor (HC-41 THIRD) | 1 |
| Çıkarıldı: 6/9 mm karışık eşleşme | 2 |
| Yeniden eşleşti (doğru boyutla) | 3 |
| Eklendi: doğru eşleşme, eski anahtar çakışması yüzünden görünmüyordu | 11 |
| Eklendi, yalnızca fixed'te: eski yöntemde sayısal hata ("SVD did not converge") | 7 |

**Doğrulanamayan kayıtlar (`unverified` sütunu):**
- Bir kaydı bu gruba koyan ölçüt: kendi videosunda dosyadaki noktaların 3 px içinde hareketli nesne bulunma oranı 0.3'ün altında. Rastgele eşleşmelerde bu oran en fazla 0.157.
- Bunlar çoğunlukla soluk PLA ve reçine parçacıkları; dedektör bu parçacıkları göremiyor.
- Kopya oldukları kanıtlanmadığı için çıkarılmadılar. Sonuçlar bu kayıtlarla ve bu kayıtlar olmadan iki şekilde verildi (`*_without_unverified.txt`).

## Ana sonuçlar

| | v30 (makale) | per_track | **fixed** | fixed, doğrulanamayanlar hariç |
|---|---|---|---|---|
| kayıt / parçacık | 293 / 161 | 288 / 162 | 295 / 164 | 251 / 147 |
| en yüksek w (cm/s) | 26.8 (C-5 9 mm) | 26.8 | **18.0** (C-3 9 mm) | |
| w (bütün parçacıklar) | 9.31 ± 3.53 | 9.28 ± 3.60 | 9.04 ± 3.28 | 9.02 ± 3.26 |
| V/w ortalama | 0.33 | 0.33 | 0.33 | |
| V/w ≥ 1 olan kayıt | 1 | 1 | 0 | |
| disk φ (%) | 23.5 | 21.2 | 22.0 | 22.1 |
| kama δ* | 10.6 | 10.3 | 9.0 | 9.2 |
| KW p, w | 1.8e-10 | 3.7e-11 | 3.3e-11 | 8.3e-10 |
| KW p, δ* | 2.1e-4 | 7.0e-3 | 4.3e-3 | 8.8e-3 |
| KW p, φ | 2.5e-6 | 1.2e-6 | 3.1e-7 | 7.8e-6 |
| KW p, V | 6.1e-3 | 5.2e-3 | 3.4e-4 | |
| **MWU δ*, disk ile diğerleri** | **2.6e-3** | **0.064** | **0.029** | **0.016** |
| MWU φ, disk ile diğerleri | 4.1e-8 | 1.4e-8 | 6.4e-9 | 2.9e-7 |
| φ–δ* r, parçacık düzeyi (p) | −0.178 (0.024) | −0.152 (0.054) | −0.176 (0.025) | −0.205 (0.013) |
| Ana ML (240): R² / LOBO | 0.909 / 0.693 | değişmedi | değişmedi | |
| S3 drag GM (Δρ ≥ 0) | 1.34 | | 1.41 | |

**3D özelliklerle ML** (`rerun_ml_v30.txt`, "3D Enhanced Ensemble" CV R²):

| Blok | v30 yeniden koşu | per_track | fixed |
|---|---|---|---|
| `fixed` (240 yoğunluk) | 0.818 | 0.814 | 0.777 |
| `fixed_noABScyl` | 0.859 | 0.782 | 0.812 |

Her iki blokta da 3D özellikler, baseline ensemble'ın gerisinde kalıyor.

**Ayakta kalanlar:**
- Şekil sıralamaları ve w, φ, V, Re için KW testleri.
- Diskin φ'sinin en yüksek olması; bu fark güçlü.
- V/w ≈ 0.33.
- "3D özellikler ML'i iyileştirmiyor" sonucu.

**Metinde dikkat edilecekler:**
- "Diskin δ*'ı diğer şekillerden düşük" (MWU) bulgusu zayıfladı:
  - fixed: p = 0.029; doğrulanamayanlar hariç p = 0.016.
  - per_track: p = 0.064.
  - Metinde geçiyorsa daha temkinli yazılmalı.
- Özet'teki ve Methods'taki pozlama/bulanıklık hesabındaki 26.8 cm/s, 18.0 cm/s olmalı.
- v30 ile fixed arasında w'si %5'ten fazla değişen 73 kayıt var, %10'dan fazla değişen 44. Bunlar yalnızca kısa takipler değil; uzun takipler de var.

## Ayrıca: kayıt zamanlamasında iki sorun (ana ML hedefini de etkiliyor olabilir)
Ana ML hedefi `w_corr`, 28.5 cm'nin video süresine bölünmesiyle bulunan hızların ortalaması. Aynı düşüşte MAK ve ANG için bu hızların oranı normalde ~0.97. İki tarihte durum farklı:

1. **11.01.2025, oran 0.59:**
   - MAK videoları işaretli bölümden uzun: takipler 28.5 cm'yi geçiyor, süre yaklaşık 1.7 kat.
   - O gün çekilenlerin hepsi reçine. Bu parçacıkların hedef hızı yaklaşık %20 düşük çıkıyor olabilir.
   - 3D'de fixed bu sorunu gideriyor. Ana ML hedefinde sorun duruyor.
2. **01.11.23, oran ~0.65:**
   - Bu bir süre sorunu değil. Aynı düşüş için MAK videosunda yaklaşık 1.5 kat fazla kare var (örneğin BSP-5 FIRST: 244 kare, ANG'de 167). İki dosya da 50 fps olarak kayıtlı.
   - Kameralardan birinin kare hızı büyük olasılıkla yanlış kaydedilmiş. Hangisi olduğu veriden anlaşılamıyor.
   - Etkilenenler: o tarihteki 5 3D kaydı (`frame_rate_issue_01_11_23` sütunu) ve ana ML hedefi.

## Çalıştırma
```
CAL_MODE=fixed python analysis_3d/batch_3d_analysis.py     # results_3d.csv
cd paper_analysis && CAL_MODE=fixed bash run_chain.sh        # bütün v30 çıktıları
python compare_runs.py <eski_dizin> <yeni_dizin>            # eski -> yeni
```
- `~/microplastic-project-corrected` bu repoyu göstermeli.
- CAL_MODE verilmezse eski davranış (per_track) çalışır.
- Repodaki `analysis_3d/results_3d.csv` bilerek v30 hâlinde bırakıldı. Hangi varyantın kullanılacağına yazarlar karar verecek.

## Ek (12.12.2026): 01.11.23'te hangi kamera yanlış?
Videolardan kare başına düşme mesafesini (sabit ölçek, takibin orta %60'ı) her kamera için ayrı ölçtüm:

| Parçacık | ANG cm/kare | MAK cm/kare | MAK/ANG | ANG, 50 fps'te | MAK, 50 fps'te | Benzer parçacıklar, diğer günler (medyan w) |
|---|---|---|---|---|---|---|
| BSP-5 | 0.196 | 0.127 | 0.65 | 9.8 cm/s | 6.4 cm/s | 8.9 cm/s (BSP-18, -16, -25, -28) |
| WSP-2 | 0.148 | 0.099 | 0.67 | 7.4 cm/s | 4.9 cm/s | 7.4 cm/s (WSP-9, -20, -4) |

ANG, 50 fps varsayımıyla benzer parçacıklarla uyuşuyor. MAK o gün yaklaşık 75 fps ile kaydetmiş, ama videoya 50 fps olarak birleştirilmiş. Bu yüzden 01.11.23 için doğru senaryo "yalnızca ANG": CV R² 0.925, LOBO 0.717. Bu tarihteki 5 3D kaydında MAK'ın zaman ekseni de 1.5 kat uzamış durumda.
