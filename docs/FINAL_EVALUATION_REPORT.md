# Nihai Model Değerlendirme Teknik Raporu (`StandardScaler + SVC RBF`)

Bu rapor, 5×5 Nested Stratified CV protokolünde 5 dış fold'un 5'inde de iç CV şampiyonu olarak belirlenen **`StandardScaler + SVC (RBF)`** modelinin kilitli hiperparametre seçimini ve `data/X_test.csv` / `data/y_test.csv` ($n = 2.709$) üzerindeki tek seferlik nihai değerlendirmesini belgeler.

---

## 1. Hiperparametre Seçimi ve Test Öncesi Kilitleme

- **Arama Uzayı (Ana 5×5 Nested CV ile Birebir Aynı, 12 Kombinasyon):**
  - `model__C`: `[0.1, 1.0, 10.0, 50.0]`
  - `model__gamma`: `["scale", 0.01, 0.1]`
- **Protokol:** Yalnızca `X_train` / `y_train` ($n = 10.834$) üzerinde 5-katlı `StratifiedKFold(random_state=42)`, birincil metrik `Macro F1`.
- **Kilitlenen Yapılandırma (`models/final_svm_lock.json`):**
  - `model__C = 10.0`, `model__gamma = "scale"`
  - 5-katlı `X_train` CV `Macro F1`: **`0.9438 ± 0.0047`** (`locked_before_test_evaluation: true`)
  - Tüm veri dosyalarının (`Dry_Bean_Dataset.xlsx`, `dry_bean_clean.csv`, `X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv`) SHA-256 parmak izleri test seti açılmadan önce kaydedildi.

---

## 2. Nihai Test Seti Sonuçları (Tek Seferlik, $n = 2.709$)

### 2.1. Genel Metrikler ve 5×5 Nested CV ile Karşılaştırma

| Metrik | 5×5 Nested CV (`X_train`, Temel Kanıt) | Nihai Test Seti (`X_test`, Tek Seferlik) |
|---|---:|---:|
| **Macro F1** *(Birincil)* | `0.9423 ± 0.0051` | **`0.9347`** |
| **Balanced Accuracy** | `0.9406 ± 0.0053` | **`0.9340`** |
| **Macro Precision** | `0.9444 ± 0.0052` | **`0.9356`** |
| **Macro Recall** | `0.9406 ± 0.0053` | **`0.9340`** |
| **Weighted F1** | `0.9312 ± 0.0046` | **`0.9236`** |
| **Weighted Precision** | — | **`0.9238`** |
| **Weighted Recall / Accuracy** | `0.9312 ± 0.0047` | **`0.9236`** |
| **Toplam Hata** | — | **`207 / 2.709` (`%7,64`)** |
| **DERMASON → SIRA / SIRA → DERMASON** | `141 / 208` (`10.834` OOF'ta `%46,8`) | **`43 / 51` (`94 / 207 = %45,41`)** |

### 2.2. Sınıf Bazlı Test Performansı

| Sınıf | Precision | Recall | F1-Skoru | Destek (`support`) |
|---|---:|---:|---:|---:|
| `BOMBAY` | `1.0000` | `1.0000` | `1.0000` | 104 |
| `HOROZ` | `0.9694` | `0.9382` | `0.9536` | 372 |
| `SEKER` | `0.9439` | `0.9532` | `0.9485` | 406 |
| `CALI` | `0.9245` | `0.9387` | `0.9315` | 326 |
| `DERMASON` | `0.9148` | `0.9238` | `0.9193` | 709 |
| `BARBUNYA` | `0.9237` | `0.9132` | `0.9184` | 265 |
| `SIRA` | `0.8726` | `0.8710` | `0.8718` | 527 |

### 2.3. Hesaplama ve Artefakt Metrikleri
- **Tam Eğitim Süresi (`n = 10.834`):** `1,1129 sn`
- **Toplu Tahmin Süresi (`n = 2.709`):** `0,7897 sn` (`0,29 ms/örnek`)
- **Tek Örnek Tahmin Süresi (`100` tekil çağrı ort.):** `3,1215 ms`
- **Tepe Bellek Kullanımı (RSS):** `1.660,45 MiB`
- **Kaydedilmiş Model Boyutu (`models/final_svm_rbf.joblib`):** `440.269 bayt` (`429,95 KB`)

---

## 3. Bilimsel Şeffaflık ve Yorumlama

1. **Nested CV vs. Tekil Test Farkı:** Nihai test `Macro F1` (`0.9347`), 5×5 Nested CV ortalamasının (`0.9423 ± 0.0051`) yaklaşık `1,5` standart sapma altındadır. Bu fark tekil %20 bölünmenin örnekleme varyansını yansıtmakta olup, test sonucuna bakılarak modelde veya hiperparametrelerde **hiçbir değişiklik yapılmamıştır**.
2. **Tarihsel Test Seti Maruziyeti:** Bu test bölünmesi projenin eski sürümünde daha önce kullanıldığı için tamamen bağımsız dış doğrulama olarak sunulmamaktadır. Yeni protokolde test seti seçim süreçlerinden tamamen izole edilmiş, temel bilimsel kanıt olarak **5×5 Nested Stratified CV** korunmuştur.
3. **Seçici Tahmin Ayrımı:** Belirsiz örneklerde tahminden kaçınmaya dayalı `coverage` / `selective_risk` bulguları (`docs/DERMASON_SIRA_RESULTS_REPORT.md`) yukarıdaki tam-kapsam (`coverage = 1.0`) test doğruluğundan tamamen ayrı tutulmuştur.
