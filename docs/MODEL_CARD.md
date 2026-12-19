# Model Card — Dry Bean Multiclass Classifier (`StandardScaler + SVC RBF`)

## 1. Model Özeti
- **Model Adı:** Dry Bean 7-Class Morphological Classifier (`StandardScaler + SVC RBF`)
- **Artefakt:** `models/final_svm_rbf.joblib` (`440.269` bayt / `429,95 KB`, SHA-256: `8e78319d5b3e4db696c6c0e3857abd6fc78f9af57bc0b408f55e8bc7758de783`)
- **Kilit Kaydı:** `models/final_svm_lock.json` (test seti açılmadan önce kilitlenmiştir)
- **Mimari:** `sklearn.pipeline.Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf", C=10.0, gamma="scale"))])`
- **Destek Vektörü Sayısı:** `1.915` (toplam `10.834` eğitim örneğinin `%17,7`'si)
- **Girdiler:** 16 sayısal morfolojik/geometrik görüntü ölçümü (`Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1`–`ShapeFactor4`)
- **Çıktılar:** 7 kayıtlı kuru fasulye sınıfı (`BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`)
- **Geliştiriciler:** Ahmet Çolak & Gürhan Boğaz (bkz. [`AUTHORS.md`](../AUTHORS.md))

---

## 2. Amaçlanan Kullanım ve Kapsam Dışı Kullanımlar
- **Amaçlanan Kullanım:** Köklü & Özkan (2020) görüntü işleme hattıyla çıkarılmış 16 morfolojik öznitelik üzerinden 7 kuru fasulye türünün çok sınıflı sınıflandırılması; eğitim, karşılaştırmalı makine öğrenmesi araştırmaları ve karar destek prototipleri.
- **Kapsam Dışı Kullanımlar:** Farklı kamera kalibrasyonu / piksel ölçeğiyle çekilmiş ham görüntülerden doğrudan tahmin (önce aynı piksel ölçekli 16 morfolojik öznitelik çıkarımı gerekir); kayıtlı 7 tür dışındaki fasulye çeşitleri (model kapalı-küme sınıflandırıcıdır).

---

## 3. Eğitim Verisi ve Ön İşleme
- **Kaynak:** UCI Machine Learning Repository — Dry Bean Dataset (ID: `602`, DOI: `10.24432/C50S4B`, lisans: `CC BY 4.0`; bkz. [`data/DATA_LICENSE.md`](../data/DATA_LICENSE.md)).
- **Temizlik ve Bölünme:** Ham `13.611` kayıttan `68` birebir tekrar (tamamı `HOROZ` sınıfı) çıkarıldı (`13.543` benzersiz örnek); `%80` eğitim (`10.834`) / `%20` test (`2.709`) stratified olarak ayrıldı (`random_state=42`, `0` çakışma).
- **Hariç Tutulan Müdahaleler:** Dermason–Sıra araştırmasında (`docs/DERMASON_SIRA_RESULTS_REPORT.md`) istatistiksel ve pratik kazanım sağlamadığı gösterilen `Feature Engineering`, `Boundary Cleaning`, `Ambiguous Suppression` ve `Threshold Tuning` nihai modele **dahil edilmemiştir**.

---

## 4. Performans Özeti

### 4.1. Temel Bilimsel Kanıt: 5×5 Nested Stratified CV (Yalnızca `X_train`, $n = 10.834$)
- **Genel Seçim Prosedürü (`5/5` dış fold'da iç CV kazananı `SVM`):**
  - **Macro F1:** `0.9423 ± 0.0051` | **Balanced Accuracy:** `0.9406 ± 0.0053` | **Weighted F1:** `0.9312 ± 0.0046` | **Accuracy:** `0.9312 ± 0.0047`
- **Nihai 5-Katlı `X_train` CV (`C=10.0, gamma='scale'`):** `Macro F1 = 0.9438 ± 0.0047`

### 4.2. Tek Seferlik Nihai Test Değerlendirmesi (`X_test`, $n = 2.709$)
- **Macro F1:** `0.9347` | **Balanced Accuracy:** `0.9340` | **Macro Precision / Recall:** `0.9356` / `0.9340`
- **Weighted F1:** `0.9236` | **Accuracy:** `0.9236` | **Toplam Hata:** `207 / 2.709` (`DERMASON ↔ SIRA`: `43 + 51 = 94` hata, toplam hataların `%45,41`'i)
- **Çalışma Maliyeti:** Eğitim `1,11 sn` | Toplu tahmin (`2.709` örnek) `0,79 sn` | Tek örnek gecikmesi `3,12 ms` | Tepe RSS `1.660,45 MiB`

### 4.3. Seçici Tahmin (Abstention) Notu — Ayrı Metrik
Tam kapsam (`coverage = 1.0`) sınıflandırma doğruluğuyla karıştırılmamalıdır: 7 sınıflı CV üzerinde en belirsiz `%5,37` örnekte tahminden kaçınıldığında ($\tau = 1.00$, `coverage = 0.9463`), seçici risk `%6,75`'ten `%5,25`'e (`covered_accuracy = %94,75`) düşmektedir.

---

## 5. Bilinen Kısıtlar ve Bilimsel Şeffaflık
1. **Tarihsel Test Seti Maruziyeti:** `X_test.csv` / `y_test.csv` bölünmesi projenin ilk (eski) sürümündeki notebooklarda kullanılmıştır. Bu yeni protokolde test seti model ve hiperparametre seçiminden kesin biçimde izole tutulmuş olsa da, nihai test skorları tamamen bağımsız dış doğrulama olarak sunulmamalı; birincil bilimsel kanıt olarak **5×5 Nested Stratified CV** sonuçları esas alınmalıdır.
2. **Sınıf Örtüşmesi:** `DERMASON` ve `SIRA` sınıfları mevcut 16 geometrik özellik uzayında doğal olarak örtüşmektedir (`SIRA` test F1: `0.8718`); bu ayrımı tam kapsamda daha ileri taşımak için renk, doku veya ham görüntü özellikleri gereklidir.
3. **Olasılık Kalibrasyonu:** Model `SVC(probability=False)` ile eğitilmiştir; karar marjı (`decision_function`) üretir, kalibre edilmiş olasılık tahmini (`predict_proba`) sunmaz.
