# Dermason–Sıra Karışıklık Araştırması — Yeniden Geliştirme Tasarımı (`B-03` & `B-04`)

Bu belge, Dry Bean veri setinde en yüksek karışıklığa yol açan **DERMASON ↔ SIRA** sınıf çiftine yönelik deneylerin (`src/dry_bean/dermason_sira.py` ve `src/dry_bean/run_dermason_sira_study.py`) bilimsel tasarımını, matematiksel gerekçelerini ve üretilecek her çıktının kaynak kod eşlemesini tanımlar.

---

## 1. Başlangıç Hata Analizi (5×5 Nested CV SVM Out-of-Fold, Yalnızca `X_train`)

Ana 5×5 Nested Stratified CV deneyinde iç CV şampiyonu olan `SVM (RBF)` modelinin `10.834` eğitim örneği üzerindeki out-of-fold tahminleri (`reports/results/nested_cv_5x5/oof_predictions.csv`) incelendiğinde:
- **Toplam 7 sınıflı hata:** `745 / 10.834` (`%6,88`)
- **DERMASON ↔ SIRA toplam hatası:** `349 / 745` (**tüm hataların `%46,8`'i**)
  - `SIRA → DERMASON`: `208` (`%27,9`)
  - `DERMASON → SIRA`: `141` (`%18,9`)
- **Örtüşme / Geçiş Bandı (Özellik Medyanları, Yalnızca `X_train`):**

| Özellik | Doğru DERMASON (`2.656`) | Hata: DERMASON→SIRA (`141`) | Hata: SIRA→DERMASON (`208`) | Doğru SIRA (`1.846`) |
|---|---:|---:|---:|---:|
| `Area` | `31.490,5` | `40.221,0` | `37.505,5` | `45.151,5` |
| `Perimeter` | `660,72` | `752,84` | `722,27` | `800,92` |
| `MajorAxisLength` | `244,99` | `280,33` | `267,45` | `301,52` |
| `MinorAxisLength` | `164,44` | `182,58` | `179,01` | `191,88` |
| `roundness` | `0,9131` | `0,8916` | `0,9024` | `0,8853` |
| `ShapeFactor1` | `0,0078` | `0,0070` | `0,0071` | `0,0067` |

Hatalı sınıflandırılan `DERMASON→SIRA` örneklerinin medyan alanı (`40.221`), `SIRA→DERMASON` örneklerinin medyan alanından (`37.506`) daha büyüktür. Bu durum, 16 boyutlu morfolojik uzayda iki sınıf arasında gerçek bir fiziksel örtüşme bandı bulunduğunu göstermektedir.

---

## 2. `B-03` Kapsamındaki Eski Deneylerle İlişki (Şeffaflık Beyanı)

Eski arşiv görsellerinde (`reports/figures/legacy_pre_leakage_fix/final_*.png`) ve eski NB04 özet tablosunda adı geçen dört deneyin (`Genel FE karşılaştırması`, `Boundary cleaning / hard_removal`, `Ambiguous sample suppression / soft_downweight`, `Weighting + threshold / multiseed delta`) kaynak kodları depoda yer almamaktadır. Bu nedenle özgün hiperparametreler ve kesin filtreleme kuralları geriye dönük doğrulanamamaktadır.

Aşağıda tanımlanan yeni uygulamalar, eski deneylerin **birebir kopyası değildir**; aynı bilimsel hipotezleri test etmek üzere **sıfırdan, sızıntısız ve tamamen tekrarlanabilir** biçimde tasarlanmıştır.

---

## 3. Yeniden Geliştirilen Beş Yöntem ve Matematiksel Gerekçeleri

Tüm yöntemler aynı dış CV bölünmelerinde, yalnızca `X_train` üzerinde (`task_mode="binary"` için $n=4.946$, `task_mode="multiclass"` için $n=10.834$ **ayrı ayrı**), nihai test setine dokunulmadan karşılaştırılır:

1. **Feature Engineering (`FeatureEngineeringTransformer`):**
   - Satır-bazlı 17 deterministik oran/çarpım/log dönüşümü ekler. Veri setinde zaten birebir cebirsel özdeşi bulunan 3 gereksiz sütun (`Major_Minor_Ratio == AspectRation`, `Area_Sqrt ∝ EquivDiameter`, `Area_ConvexArea_Ratio == Solidity`) dışarıda bırakılmıştır. `Pipeline` içinde ölçeklenir.
2. **Boundary Cleaning (`BoundaryCleaningClassifier` — `hard_removal`):**
   - Yalnızca eğitim fold'u `(X_tr, y_tr)` içinde 3-katlı iç OOF ile karar marjı $|f(x_i)|$ hesaplanır. İç OOF'ta **yanlış sınıflandırılan ve marjı en düşük $q$ kantilinde kalan** eğitim örnekleri yalnızca `X_tr`'den çıkarılır (`q ∈ {0.02, 0.05, 0.10}`, iç CV ile seçilir). Doğrulama fold'undan tek bir örnek bile silinmez.
3. **Ambiguous Sample Suppression (`AmbiguousSampleWeightingClassifier` — `soft_downweight`):**
   - Yalnızca eğitim fold'unda marjı en düşük $q$ kantilindeki belirsiz örneklere `sample_weight = w` (`q ∈ {0.05, 0.10}`, `w ∈ {0.25, 0.50}`, iç CV ile seçilir) atanır; diğer örnekler `1.0` ağırlıkta kalır. Doğrulama fold'u tamamen dokunulmazdır.
   - **Ayrı Seçici Tahmin (Abstention) Denetimi (`compute_selective_prediction_metrics`):** Karar marjı $\tau \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ altında tahminden kaçınma uygulanırsa **`coverage`** (tahmin edilen oran) ve **`selective_risk`** ($1 - \text{covered\_accuracy}$) tam-kapsam metriklerinden ayrı raporlanır.
4. **Threshold Tuning (`NestedThresholdTunedClassifier`):**
   - İkili görevde: iç 3-katlı OOF skorları üzerinden Macro F1'i maksimize eden $\tau^* \in [-1.0, 1.0]$ (41 nokta, eşitlikte $0$'a en yakın) seçilir.
   - 7 sınıflı görevde: yalnızca top-2 tahmini `{DERMASON, SIRA}` olan örneklerde `SIRA` skoruna $\delta^* \in [-0.5, 0.5]$ pairwise ötelemesi iç CV ile seçilir; diğer 5 sınıfa müdahale edilmez.
5. **Multiseed Kararlılık Analizi (`evaluate_dermason_sira_methods_multiseed`):**
   - 5 farklı dış CV tohumu (`42, 52, 62, 72, 82`) × 5 katman = **25 dış fold / yöntem**. Tüm yöntemler her tohumda birebir aynı dış fold'ları paylaşır; `delta_macro_f1_vs_baseline`, `positive_seed_ratio` ve `positive_fold_ratio` raporlanır.

---

## 4. Çıktı Dosyaları ve Üretici Kod Eşlemesi

Tüm çıktılar `python src/dry_bean/run_dermason_sira_study.py` komutuyla tek seferde üretilir:

| Çıktı Dosyası | Üretici Fonksiyon / Modül |
|---|---|
| `reports/results/dermason_sira_study/binary_methods_folds.csv` | `evaluate_dermason_sira_methods_multiseed(..., task_mode="binary")` |
| `reports/results/dermason_sira_study/binary_methods_summary.csv` | `evaluate_dermason_sira_methods_multiseed(..., task_mode="binary")` |
| `reports/results/dermason_sira_study/binary_selective_prediction.csv` | `compute_selective_prediction_metrics(...)` (ikili) |
| `reports/results/dermason_sira_study/multiclass_methods_folds.csv` | `evaluate_dermason_sira_methods_multiseed(..., task_mode="multiclass")` |
| `reports/results/dermason_sira_study/multiclass_methods_summary.csv` | `evaluate_dermason_sira_methods_multiseed(..., task_mode="multiclass")` |
| `reports/results/dermason_sira_study/multiclass_selective_prediction.csv` | `compute_selective_prediction_metrics(...)` (7 sınıflı) |
| `reports/results/dermason_sira_study/study_metadata.json` | `run_dermason_sira_study.main()` |
| `reports/figures/dermason_sira_study/binary_methods_delta.png` | `run_dermason_sira_study._plot_delta_comparison()` |
| `reports/figures/dermason_sira_study/binary_selective_risk.png` | `run_dermason_sira_study._plot_selective_risk()` |
| `reports/figures/dermason_sira_study/multiclass_methods_delta.png` | `run_dermason_sira_study._plot_delta_comparison()` |
| `reports/figures/dermason_sira_study/multiclass_selective_risk.png` | `run_dermason_sira_study._plot_selective_risk()` |

---

## 5. Planlanan Tam Ölçekli Deney Hesaplama Maliyeti

`5 tohum × 5 dış fold = 25 dış fold`, iç CV `3 fold`, `search_n_jobs = 8` (12 çekirdekli CPU):

| Çalışma | Örnek Sayısı (`X_train`) | Yöntem Sayısı | Tahmini Toplam SVC Fit | Tahmini Süre (8 işçi) |
|---|---:|---:|---:|---:|
| **İkili Dermason–Sıra** | `4.946` | 5 (Baseline + 4 yöntem) | ~`2.350` küçük ikili SVC | **~1 – 2 dk** |
| **7 Sınıflı Genel Etki** | `10.834` | 5 (Baseline + 4 yöntem) | ~`2.350` 7-sınıflı SVC | **~3 – 5 dk** |
| **TOPLAM** | — | — | **~`4.700` fit** | **~4 – 7 dk** |
