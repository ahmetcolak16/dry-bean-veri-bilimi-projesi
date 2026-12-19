# Dry Bean Sınıflandırma ve Hata Analizi

[![CI](https://github.com/ahmetcolak16/dry-bean-veri-bilimi-projesi/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmetcolak16/dry-bean-veri-bilimi-projesi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-3776AB.svg)](pyproject.toml)
[![Coverage](https://img.shields.io/badge/Coverage-95.48%25-brightgreen.svg)](tests/)

[English](README.md) | **Türkçe**

**UCI Dry Bean Veri Kümesi** (`13.611` ham kayıt, tekrar temizliği sonrası `13.543` benzersiz örnek, `7` fasulye türü ve `16` morfolojik özellik) üzerinde bilimsel olarak denetlenmiş ve yeniden üretilebilir çok sınıflı makine öğrenmesi projesidir. Proje; veri sızıntısız **5×5 Nested Stratified Cross-Validation**, **5 tohum × 5 fold Dermason–Sıra hata analizi** (negatif sonuçlar ve seçici tahmin dahil), kilitlenmiş **nihai SVM (RBF) değerlendirmesi** ve test edilmiş **Python paketi ile tahmin CLI'ı** içerir.

> **CI Doğrulaması:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) iş akışı (Ruff, ≥%85 dal kapsamlı 31 `pytest` testi, CLI duman testi ve `pip-audit`) **Python 3.11, 3.12, 3.13 ve 3.14** sürümlerinde başarıyla doğrulanmıştır.

---

## Projenin Amacı ve Araştırma Problemi

1. **Adil çok sınıflı karşılaştırma:** Altı klasik makine öğrenmesi modelini (`SVM`, `MLP`, `KNN`, `Random Forest`, `Decision Tree`, `GaussianNB`) ve iki `DummyClassifier` referansını ortak dış CV bölmeleri ve sızıntısız `Pipeline` ön işleme ile karşılaştırmak.
2. **Hata darboğazını teşhis etmek:** Toplam test hatalarının **%45,41'ini** (`94 / 207`) oluşturan **DERMASON–SIRA** karışıklığının kök nedenlerini incelemek.
3. **Şeffaf negatif sonuç raporlaması:** Dört müdahaleyi (*Feature Engineering*, *Boundary Cleaning*, *Ambiguous Suppression*, *Threshold Tuning*) doğrulama örneklerini silmeden 5 tohum × 5 fold boyunca sınamak.
4. **Yazılım mühendisliği kalitesi:** Projeyi `pyproject.toml` ile paketlemek, `ruff` statik analizinden geçirmek, `31` otomatik test (%95,48 birleşik kapsam) yazmak ve girdi doğrulamalı `dry-bean-predict` CLI'ını sunmak.

---

## Veri Kümesi Özeti

- **Kaynak:** UCI Machine Learning Repository — Dry Bean Dataset (Koklu & Ozkan, 2020; DOI: `10.24432/C50S4B`)
- **Lisans:** CC BY 4.0 (bkz. [`data/DATA_LICENSE.md`](data/DATA_LICENSE.md))
- **Ön işleme:** `68` birebir tekrarlı kayıt bölünme *öncesinde* kaldırıldı → `13.543` benzersiz örnek (`10.834` eğitim / `2.709` stratified test, `random_state=42`). Eksik değer yoktur.
- **Özellikler:** `16` sürekli morfolojik ölçüm (boyut, şekil ve şekil faktörleri).
- **Sınıflar (7):** `BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`.

---

## Ana Model Karşılaştırması (5×5 Nested Stratified CV — Yalnızca `X_train`)

Tüm modeller `X_train` (`n = 10.834`) üzerinde **birebir aynı 5 dış fold** ile değerlendirilmiştir. Hiperparametre seçimi yalnızca iç 5-katlı CV (`scoring="f1_macro"`) içerisinde yapılmış, `X_test` bu süreçte hiç okunmamıştır.

| Model | Macro F1 (Ort. ± SS) | Weighted F1 (Ort. ± SS) | Accuracy (Ort. ± SS) | Balanced Accuracy | Ort. Eğitim Süresi (s) | Tek Örnek Süresi (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **0.9423 ± 0.0051** | **0.9312 ± 0.0046** | **0.9312 ± 0.0047** | **0.9406 ± 0.0053** | 0.796 | 2.81 |
| MLP Classifier | 0.9392 ± 0.0055 | 0.9277 ± 0.0054 | 0.9275 ± 0.0055 | 0.9376 ± 0.0059 | 2.192 | 2.34 |
| KNN | 0.9365 ± 0.0053 | 0.9239 ± 0.0055 | 0.9239 ± 0.0057 | 0.9348 ± 0.0056 | 0.013 | 2.99 |
| Random Forest | 0.9364 ± 0.0063 | 0.9253 ± 0.0059 | 0.9253 ± 0.0060 | 0.9346 ± 0.0064 | 11.795 | 41.14 |
| Decision Tree | 0.9232 ± 0.0075 | 0.9117 ± 0.0098 | 0.9115 ± 0.0101 | 0.9216 ± 0.0077 | 0.212 | 1.58 |
| GaussianNB (Ölçekli) | 0.9066 ± 0.0071 | 0.8971 ± 0.0067 | 0.8970 ± 0.0069 | 0.9077 ± 0.0061 | 0.018 | 2.23 |
| Dummy (Stratified) | 0.1515 ± 0.0057 | 0.1804 ± 0.0036 | 0.1809 ± 0.0035 | 0.1515 ± 0.0054 | 0.001 | 1.07 |
| Dummy (Most Frequent) | 0.0593 ± 0.0001 | 0.1087 ± 0.0002 | 0.2619 ± 0.0003 | 0.1429 ± 0.0000 | 0.001 | 0.26 |

> **Önemli düzeltme (GaussianNB):** Ham özellik varyanslarındaki aşırı büyüklük farkının (`Area` ve `ShapeFactor2`) yol açtığı `var_smoothing` bozulması, `Pipeline` içine `StandardScaler` eklenerek giderildi ve Macro F1 **0.9066 ± 0.0071** düzeyine ulaştı.

<p align="center">
  <img src="reports/figures/nested_cv_5x5/model_comparison_macro_f1.png" alt="5x5 Nested CV Model Karşılaştırması" width="700">
</p>

---

## Nihai Kilitli Model Performansı (`X_test`, Tek Seferlik Değerlendirme)

Dermason–Sıra müdahalelerinin hiçbiri istatistiksel olarak anlamlı bir kazanç sağlamadığı için nihai modele **dahil edilmedi**. Test seti açılmadan önce `StandardScaler + SVC(kernel="rbf", C=10.0, gamma="scale")` hattı `X_train` üzerinde 5-katlı Stratified CV ile kilitlendi ve SHA-256 parmak izleri `models/final_svm_lock.json` dosyasına kaydedildi.

| Metrik | Değer | Operasyonel Özellik | Değer |
| :--- | :---: | :--- | :---: |
| **Macro F1** | **0.9347** | Eğitim Süresi (`n = 10.834`) | `1.1129 s` |
| **Weighted F1** | **0.9236** | Toplu Tahmin Süresi (`n = 2.709`) | `0.7897 s` |
| **Accuracy** | **0.9236** | Tek Örnek Tahmin Süresi | `3.1215 ms` |
| **Balanced Accuracy** | **0.9340** | Model Dosya Boyutu | `429.95 KB` (`440,269 B`) |
| **Toplam Test Hatası** | `207 / 2.709` | Tepe RAM (değerlendirme betiği) | `1,660.45 MiB` |
| **DERMASON ↔ SIRA Hatası** | `94` (`43 D→S`, `51 S→D`; **%45,41**) | Model SHA-256 (ön ek) | `8e78319d5b3e4db6...` |

**Sınıf Bazlı Test F1:** `BOMBAY` **1.0000** · `HOROZ` **0.9536** · `SEKER` **0.9485** · `CALI` **0.9315** · `DERMASON` **0.9193** · `BARBUNYA` **0.9184** · `SIRA` **0.8718**.

<p align="center">
  <img src="reports/figures/final_model/final_svm_test_confusion_matrix.png" alt="Nihai SVM RBF Test Confusion Matrix" width="600">
</p>

> **Bilimsel şeffaflık:** `X_test`, projenin eski (denetim öncesi) notebook sürümünde kullanılmıştır. Yeni protokolde model seçimi ve ayarlamadan tamamen izole edilmiş olsa da bu metrikler tek başına dış doğrulama olarak değil, ana **5×5 Nested CV** kanıtıyla birlikte değerlendirilmelidir. Ayrıntılar: [`docs/FINAL_EVALUATION_REPORT.md`](docs/FINAL_EVALUATION_REPORT.md) ve [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## Dermason–Sıra Hata Analizi (Negatif Sonuçlar ve Seçici Tahmin)

Kolinearite tekil permutation importance değerlerini bozduğu için önce **Gruplanmış Permutation Importance** (`Spearman |ρ| ≥ 0.90`, yalnızca `X_train` CV) çalıştırıldı. 7 özellikli boyut kümesi (`Area, Perimeter, MajorAxisLength, MinorAxisLength, ConvexArea, EquivDiameter, ShapeFactor1`) **0.3574 ± 0.0043** Macro F1 düşüşüyle baskın çıkarken onu `roundness` (**0.0497 ± 0.0043**) izledi.

Ardından dört müdahale **5 tohum (`42, 52, 62, 72, 82`) × 5 dış fold** üzerinde sınandı (Nadeau–Bengio düzeltmeli *t*-testi + Holm–Bonferroni düzeltmesi):

| Yöntem (Baseline SVC RBF'e göre) | İkili Δ Macro F1 | İkili `p_Holm` | 7 Sınıflı Δ Macro F1 | 7 Sınıflı `p_Holm` |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`SVC RBF`) | `0.0000` (`0.9277`) | — | `0.0000` (`0.9435`) | — |
| Feature Engineering | `-0.0013` | `0.8230` | `+0.0002` | `1.0000` |
| Boundary Cleaning (Sert Çıkarma) | `-0.0011` | `0.8230` | `-0.0000` | `1.0000` |
| Ambiguous Suppression (Yumuşak Ağırlık) | `-0.0016` | `0.8230` | `-0.0007` | `1.0000` |
| Threshold Tuning (Nested CV) | `-0.0018` | `0.8230` | `-0.0000` | `1.0000` |

**Sonuç:** Hiçbir müdahale istatistiksel veya pratik olarak anlamlı iyileşme sağlamadı (`p_Holm ≥ 0.8230`). Dermason–Sıra karışıklığı basit bir eşik hatasından değil, iki sınıfın gerçek morfolojik örtüşmesinden kaynaklanmaktadır.

**Seçici Tahmin (Tahminden Kaçınma / Abstention):** Karar marjı eşiği kullanmak kapsam (coverage) ile hata riski arasında ödünleşim kurar; bu normal tam kapsamlı doğrulukla karıştırılmamalıdır:
- **7 sınıflı (`τ = 1.0`):** `%94,63` kapsam (`fold başına ~116,4 çekimser`) ile seçici risk `%6,75` → `%5,25` düzeyine iner (kapsanan doğruluk `%94,75`).
- **İkili Dermason–Sıra (`τ = 1.0`):** `%82,15` kapsam ile seçici risk `%7,03` → `%2,16` düzeyine iner (kapsanan doğruluk `%97,84`).

<p align="center">
  <img src="reports/figures/dermason_sira_study/binary_methods_delta.png" alt="İkili Dermason-Sıra Müdahale Farkları" width="520">
  <img src="reports/figures/dermason_sira_study/binary_selective_risk.png" alt="İkili Dermason-Sıra Kapsam vs Seçici Risk" width="520">
</p>

Ayrıntılar: [`docs/DERMASON_SIRA_STUDY_DESIGN.md`](docs/DERMASON_SIRA_STUDY_DESIGN.md) · [`docs/DERMASON_SIRA_RESULTS_REPORT.md`](docs/DERMASON_SIRA_RESULTS_REPORT.md).

---

## Kurulum ve Kullanım

> **Python uyumluluğu:** `requires-python = ">=3.11"` (sabitlenmiş `numpy==2.4.4`, `pandas==3.0.2`, `scikit-learn==1.8.0` ve `scipy==1.17.1` üst verileriyle doğrulanmıştır). GitHub Actions CI üzerinde **Python 3.11, 3.12, 3.13 ve 3.14** sürümlerinde başarıyla doğrulanmıştır; Python 3.10 bu sabit sürümlerle **uyumlu değildir**.

```bash
# 1. Sanal ortam oluştur ve etkinleştir
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Paketi geliştirme ve kalite araçlarıyla kur
python -m pip install -e ".[dev]"

# 3. Ham Excel'den kanonik CSV bölmelerini yeniden üret (isteğe bağlı)
dry-bean-prepare-data

# 4. Kilitli nihai model ile toplu CSV tahmini
dry-bean-predict --input-csv data/sample_beans_input.csv --output-csv tahminler.csv

# 5. Tek örnek tahmini (virgülle ayrılmış 16 özellik)
dry-bean-predict --single-features "28395,610.291,208.178117,173.888747,1.197191,0.549812,28715,190.141097,0.763923,0.988856,0.958027,0.913358,0.007332,0.003147,0.834222,0.998724"

# 6. Statik analiz ve otomatik testler (satır ve dal kapsamı dahil)
ruff check src tests
pytest --cov=src/dry_bean --cov-branch --cov-report=term-missing --cov-fail-under=85 tests/
```

> **Güvenlik uyarısı:** `models/final_svm_rbf.joblib` dosyası Python `pickle`/`joblib` formatındadır. Yalnızca güvenilir ve SHA-256 doğrulaması yapılmış `.joblib` dosyalarını yükleyiniz; güvenilmeyen pickle dosyaları rastgele kod çalıştırabilir.

---

## Proje Mimarisi ve Klasör Yapısı

```text
dry-bean-veri-bilimi-projesi-main/
├── .github/workflows/ci.yml      # GitHub Actions CI (Ruff, pytest, kapsam, CLI, pip-audit)
├── data/                         # Ham Excel, temiz CSV bölmeleri, örnek CLI girdisi, DATA_LICENSE.md
├── docs/                         # Metodoloji, Model Card, deney raporları, kaynaklar, LEARNING_GUIDE_TR.md
├── models/                       # Kilitli nihai SVM modeli, kilit dosyası ve SHA-256 üst verileri
├── notebooks/                    # Orijinal ve denetlenmiş notebooklar (00–04)
├── reports/
│   ├── figures/                  # Deney grafikleri (nested_cv_5x5, dermason_sira_study, final_model)
│   └── results/                  # Tekrarlanabilir CSV/JSON sonuçları ve deney üst verileri
├── src/dry_bean/
│   ├── config.py                 # Merkezi rastgelelik tohumları, etiketler, Pipeline'lar ve ızgaralar
│   ├── paths.py                  # Kök dizin çözümü, SHA-256 ve RSS bellek yardımcıları
│   ├── data_prep.py              # Deterministik veri temizleme, bölme ve ölçekleme CLI'ı
│   ├── evaluation.py             # Ortak 5x5 Nested CV ve metrik hesaplama motoru
│   ├── grouped_importance.py     # Korelasyon kümeli permutation importance (yalnızca eğitim)
│   ├── dermason_sira.py          # Yeniden geliştirilen müdahaleler, istatistik testler & seçici risk
│   ├── cli.py                    # Girdi doğrulamalı tahmin CLI'ı (dry-bean-predict)
│   ├── run_nested_cv.py          # 5x5 Nested CV çalıştırıcısı
│   ├── run_dermason_sira_study.py# 5 tohumlu Dermason-Sıra çalışma çalıştırıcısı
│   └── run_final_evaluation.py   # Kilitli nihai model eğitim & test değerlendirme çalıştırıcısı
├── tests/                        # 31 otomatik test (%96,99 satır / %86,73 dal / %95,48 birleşik)
├── AUTHORS.md                    # Ortak sahiplik ve katkı yapısı
├── THIRD_PARTY_NOTICES.md        # Veri seti ve bağımlılık lisans ayrımı
├── pyproject.toml                # Paketleme, CLI giriş noktaları, Ruff ve pytest ayarları
├── requirements.txt              # Sabitlenmiş çalışma zamanı bağımlılıkları
└── requirements-dev.txt          # Geliştirme, kalite ve notebook bağımlılıkları
```

---

## Sınırlılıklar, Lisanslar ve Katkılar

- **Tarihsel test seti maruziyeti:** `X_test`, eski notebook sürümünde kullanıldığı için nihai test sonuçları Nested CV sonuçlarıyla birlikte okunmalıdır.
- **Dış veri seti doğrulaması yok:** Başarım yalnızca kontrollü laboratuvar görüntülerinden oluşan tek bir veri setini temsil eder.
- **Veri seti ve kaynaklar:** UCI Dry Bean veri seti **CC BY 4.0** lisanslıdır ([`data/DATA_LICENSE.md`](data/DATA_LICENSE.md)). Telifli PDF makaleleri depoda barındırılmaz; atıf ve DOI listesi [`docs/REFERENCES.md`](docs/REFERENCES.md) ve [`docs/references.bib`](docs/references.bib) dosyalarındadır.
- **Üçüncü taraf paketler:** Tüm çalışma zamanı bağımlılıkları permisif lisanslıdır (BSD-3-Clause, MIT, Matplotlib); ayrıntılar için [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Ortak yazarlar ve lisans:** Özgün kaynak kodları, notebooklar, testler ve dokümantasyon **Ahmet Çolak** ve **Gürhan Boğaz** ortak sahipliğindedir ([`AUTHORS.md`](AUTHORS.md)) ve **MIT Lisansı** ([`LICENSE`](LICENSE)) altında yayımlanmaktadır. Üçüncü taraf veri kümesi (`CC BY 4.0`) ve bağımlılıklar kendi lisanslarını korur.
- **Kişisel öğrenme rehberi:** Tüm algoritmalar, istatistiksel testler, düzeltmeler ve mühendislik kararlarını mülakat sorularıyla anlatan kapsamlı Türkçe rehber: [`docs/LEARNING_GUIDE_TR.md`](docs/LEARNING_GUIDE_TR.md).
