# Dermason–Sıra Araştırması — Teknik Bulgular ve Bilimsel Değerlendirme Raporu

Bu rapor, Dry Bean veri setinde en yüksek karışıklığa yol açan **DERMASON ↔ SIRA** sınıf çifti için yeniden geliştirilen beş yöntemin (`Baseline`, `Feature Engineering`, `Boundary Cleaning`, `Ambiguous Suppression`, `Threshold Tuning`) ve seçici tahmin (`Selective Prediction`) analizinin **5 tohum (`42, 52, 62, 72, 82`) × 5 ortak dış CV fold × 3 iç CV fold** sonuçlarını sunar.

> **Bilimsel Kısıt ve İzolasyon:** Tüm deneyler yalnızca `data/X_train.csv` ve `data/y_train.csv` üzerinde yürütülmüştür (`held_out_test_used: false`). Doğrulama fold'larından hiçbir örnek silinmemiştir. İstatistiksel anlamlılık, tekrarlı CV bağımlılığını düzelten **Nadeau & Bengio (2003) eşleştirilmiş t-testi** ve çoklu karşılaştırmalar için **Holm–Bonferroni** düzeltmesiyle hesaplanmıştır.

---

## 1. Deney Yapılandırması ve Kaynak Kullanımı

- **İkili Görev (`n = 4.946`):** `340,94 sn` (~5,7 dk)
- **7 Sınıflı Görev (`n = 10.834`):** `748,66 sn` (~12,5 dk)
- **Toplam Süre:** `1.102,77 sn` (~18,4 dk) | **Tepe Bellek (RSS):** `1.696,36 MiB`
- **Ön Kontrol:** 7 sınıflı `SVC(decision_function_shape='ovr')` için `argmax(decision_function) == predict` eşleşmesi **`%100,0`** doğrulandı.

---

## 2. İkili Dermason–Sıra Sonuçları (25 Ortak Dış Fold, $n = 4.946$)

| Yöntem | Macro F1 (Ort. ± SS) | Weighted F1 | Accuracy | Balanced Acc | Dermason F1 (P / R) | Sıra F1 (P / R) | D→S / S→D / Toplam Hata | $\Delta$ Macro F1 (%$\Delta$) | Pozitif Tohum / Fold | NB $t$ ($p_{\text{Holm}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (SVC RBF)** | **`0.9277 ± 0.0099`** | `0.9295` | `0.9297` | `0.9255` | `0.9396` (`0.926/0.954`) | `0.9158` (`0.935/0.897`) | `26.3 / 43.3 / 69.6` | `0.0000` (`0.00%`) | — | — |
| `Boundary Cleaning` | `0.9266 ± 0.0096` | `0.9284` | `0.9286` | `0.9245` | `0.9387` (`0.925/0.953`) | `0.9145` (`0.934/0.896`) | `26.9 / 43.7 / 70.6` | `-0.0011` (`-0.12%`) | `0/5` / `6/25` | `-0.84` (`0.823`) |
| `Feature Engineering` | `0.9264 ± 0.0102` | `0.9282` | `0.9284` | `0.9242` | `0.9385` (`0.925/0.953`) | `0.9142` (`0.934/0.895`) | `26.7 / 44.1 / 70.8` | `-0.0013` (`-0.14%`) | `0/5` / `7/25` | `-1.19` (`0.823`) |
| `Ambiguous Suppression` | `0.9262 ± 0.0092` | `0.9279` | `0.9281` | `0.9241` | `0.9382` (`0.925/0.951`) | `0.9141` (`0.932/0.897`) | `27.6 / 43.5 / 71.1` | `-0.0016` (`-0.17%`) | `0/5` / `8/25` | `-0.95` (`0.823`) |
| `Threshold Tuning` | `0.9259 ± 0.0092` | `0.9277` | `0.9279` | `0.9238` | `0.9381` (`0.925/0.952`) | `0.9138` (`0.933/0.895`) | `27.2 / 44.1 / 71.3` | `-0.0018` (`-0.19%`) | `0/5` / `3/25` | `-1.30` (`0.823`) |

**Yorum:** İkili problemde 4 deneysel yöntemin tamamı **5 tohumun 5'inde de (`0/5`)** Baseline'ın gerisinde kalmıştır. Hiçbir yöntem istatistiksel ($p_{\text{Holm}} = 0.823$) veya pratik bir iyileştirme sağlamamıştır.

---

## 3. Yedi Sınıflı Genel Model Sonuçları (25 Ortak Dış Fold, $n = 10.834$)

| Yöntem | Macro F1 (Ort. ± SS) | Weighted F1 | Accuracy | Balanced Acc | Dermason F1 (P / R) | Sıra F1 (P / R) | D→S / S→D / Toplam Hata | $\Delta$ Macro F1 (%$\Delta$) | Pozitif Tohum / Fold | NB $t$ ($p_{\text{Holm}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Feature Engineering` | `0.9437 ± 0.0047` | `0.9329` | `0.9329` | `0.9422` | `0.9269` (`0.916/0.938`) | `0.8810` (`0.886/0.877`) | `26.7 / 41.0 / 145.5` | `+0.0002` (`+0.02%`) | `4/5` / `15/25` | `+0.25` (`1.000`) |
| **Baseline (SVC RBF)** | **`0.9435 ± 0.0048`** | `0.9325` | `0.9325` | `0.9420` | `0.9262` (`0.916/0.937`) | `0.8804` (`0.883/0.878`) | `28.0 / 40.4 / 146.2` | `0.0000` (`0.00%`) | — | — |
| `Threshold Tuning` | `0.9435 ± 0.0048` | `0.9325` | `0.9325` | `0.9419` | `0.9265` (`0.917/0.936`) | `0.8795` (`0.881/0.878`) | `28.0 / 40.3 / 146.4` | `-0.00001` (`-0.001%`) | `3/5` / `14/25` | `-0.06` (`1.000`) |
| `Boundary Cleaning` | `0.9435 ± 0.0046` | `0.9324` | `0.9325` | `0.9416` | `0.9265` (`0.908/0.946`) | `0.8791` (`0.894/0.865`) | `22.7 / 45.6 / 146.2` | `-0.00004` (`-0.003%`) | `2/5` / `14/25` | `-0.03` (`1.000`) |
| `Ambiguous Suppression` | `0.9428 ± 0.0050` | `0.9315` | `0.9314` | `0.9415` | `0.9242` (`0.921/0.928`) | `0.8784` (`0.873/0.884`) | `32.6 / 38.0 / 148.6` | `-0.0007` (`-0.08%`) | `0/5` / `6/25` | `-0.88` (`1.000`) |

**Yorum:** 7 sınıflı modelde `Feature Engineering`'in `+0.00021` (`+%0,022`) farkı ne **istatistiksel olarak anlamlı** ($t = 0.25$, $p_{\text{Holm}} = 1.000$) ne de **pratik olarak kayda değerdir** (fold başına ortalama `2.167` örnekte `0,76` örnek fark). `Boundary Cleaning` yalnızca hata yönünü değiştirmiştir (`D→S` `28,0 → 22,7` azalırken `S→D` `40,4 → 45,6` artmış, toplam hata `146,2` sabit kalmıştır). `Ambiguous Suppression` ise `0/5` tohumda kazanım vererek performansı düşürmüştür.

---

## 4. Seçici Tahmin (Abstention): Coverage vs. Selective Risk

Tam kapsamda (`coverage = 1.0`) çözülemeyen örtüşme bandında, belirsiz örneklerde tahminden kaçınmanın etkisi:

| Görev | Marj Eşiği ($\tau$) | Coverage (Ort. ± SS) | Selective Risk (Ort. ± SS) | Covered Accuracy | Covered Macro F1 | Kaçınılan Örnek / Fold |
|---|---:|---:|---:|---:|---:|---:|
| **İkili** | `0.00` | `1.0000 ± 0.0000` | `0.0703 ± 0.0096` | `0.9297` | `0.9277` | `0.0` |
| **İkili** | `0.50` | `0.9201 ± 0.0087` | `0.0437 ± 0.0070` | `0.9563` | `0.9549` | `79.1` |
| **İkili** | `1.00` | `0.8215 ± 0.0112` | **`0.0216 ± 0.0052`** | `0.9784` | `0.9777` | `176.6` |
| **7 Sınıf** | `0.00` | `1.0000 ± 0.0000` | `0.0675 ± 0.0054` | `0.9325` | `0.9435` | `0.0` |
| **7 Sınıf** | `1.00` | `0.9463 ± 0.0075` | **`0.0525 ± 0.0057`** | `0.9475` | `0.9553` | `116.4` |

---

## 5. Nihai Bilimsel Sonuç

1. **Olumsuz (Negatif) Bulguların Bilimsel Değeri:** Mevcut 16 morfolojik özellik üzerinde `Feature Engineering`, `Boundary Cleaning`, `Ambiguous Suppression` ve `Threshold Tuning` yöntemlerinin hiçbiri ne ikili ne de 7 sınıflı görevde `Baseline (SVC RBF)` üzerinde istatistiksel veya pratik olarak güvenilir bir iyileştirme sağlamamıştır ($p_{\text{Holm}} \ge 0.823$).
2. **Kök Neden:** OOF medyan analizi ve gruplanmış permutation importance (`Boyut/Çevre` grubu `0.3574` vs `roundness` `0.0497`), Dermason–Sıra hatalarının model eksikliğinden değil, 16 geometrik ölçümle tam ayrıştırılamayan doğal bir morfolojik örtüşmeden kaynaklandığını doğrulamaktadır.
3. **Pratik Çıkarım:** Üretim hattında yüksek kesinlik gerekiyorsa karar marjı tabanlı **seçici tahmin (abstention)** ile en belirsiz `%5,4` (7-sınıf) veya `%17,9` (ikili) tanenin ikincil incelemeye aktarılması seçici riski belirgin biçimde düşürür; tam kapsamda daha yüksek ayrım için ham görüntü/renk/doku özellikleri gereklidir.
4. **Dış CV Seçim Uyarısı:** Yukarıdaki karşılaştırmada en yüksek görünen tekil dış CV skoru bağımsız nihai test başarısı olarak sunulmamalıdır; nihai model seçimi yalnızca ana 5×5 Nested CV iç seçim prosedürü (`SVM`, 5/5 fold) üzerinden belirlenmiştir.
