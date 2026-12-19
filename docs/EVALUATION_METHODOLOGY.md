# Bilimsel Değerlendirme Metodolojisi ve Deney Protokolü

Bu belge, Dry Bean veri seti üzerindeki altı ana sınıflandırma modeli (`GaussianNB`, `KNN`, `Decision Tree`, `SVM`, `Random Forest`, `MLP`) ve `DummyClassifier` referans modelleri için oluşturulan sızıntısız değerlendirme protokolünü (`src/dry_bean/`) tanımlar.

---

## 1. `GaussianNB` Ölçekleme ve `var_smoothing` Düzeltmesi (`B-02`)

### 1.1. Matematiksel Gerekçe
Scikit-learn `GaussianNB` uygulaması, sayısal kararlılık amacıyla her sınıf $c$ ve her özellik $j \in \{1, \dots, d\}$ için tahmin edilen varyansa ortak bir sabit ekler:

$$\tilde{\sigma}_{c,j}^2 = \hat{\sigma}_{c,j}^2 + \epsilon, \qquad \epsilon = \text{var\_smoothing} \times \max_{k \in \{1, \dots, d\}} \operatorname{Var}(X_k)$$

Dry Bean eğitim setinde (`data/X_train.csv`, $n = 10.834$) özellik varyansları **15 mertebe** boyunca değişmektedir:
- En büyük varyans: $\operatorname{Var}(\text{ConvexArea}) = 8.8814 \times 10^{8}$
- Varsayılan $\text{var\_smoothing} = 10^{-9}$ ile eklenen sabit: $\epsilon = 0.88814$
- En küçük varyanslar: $\operatorname{Var}(\text{ShapeFactor2}) = 3.55 \times 10^{-7}$ ($\epsilon / \operatorname{Var} \approx 2.50 \times 10^{6}$), $\operatorname{Var}(\text{ShapeFactor1}) = 1.27 \times 10^{-6}$ ($\approx 6.97 \times 10^{5}$), $\operatorname{Var}(\text{roundness}) = 3.50 \times 10^{-3}$ ($\approx 254$).

Sonuç olarak ham (ölçeklenmemiş) veride `GaussianNB`, 16 özelliğin **10'unun varyansını 15× ile 2.500.000× arasında şişirerek** bu özelliklerin koşullu log-olasılık farklarını neredeyse sıfırlamıştır.

### 1.2. Düzeltme ve `var_smoothing` Arama Aralığı
- **Düzeltme:** `Pipeline([("scaler", StandardScaler()), ("model", GaussianNB())])` kullanılarak her eğitim katmanında tüm özelliklerin varyansı $\approx 1.0$'a eşitlenir; böylece $\epsilon = \text{var\_smoothing} \times 1.0$ tüm 16 özelliğe orantılı etki eder.
- **Arama Aralığı:** `np.logspace(-11, -3, 9)` (`1e-11` ile `1e-3` arasında 9 logaritmik nokta). `1e-11`–`1e-9` aralığı saf sayısal kararlılığı, `1e-8`–`1e-3` aralığı ise yüksek korelasyonlu morfolojik özelliklerde hafif varyans düzenlileştirmesini (variance regularization) dengeli bir bütçeyle tarar.

---

## 2. Ortak Nested Stratified Cross-Validation Protokolü (`B-05`)

- **Veri Kapsamı:** Tüm model geliştirme, hiperparametre araması ve model ailesi seçimi **yalnızca `data/X_train.csv` ve `data/y_train.csv` ($n = 10.834$)** üzerinde yürütülür. Nihai test seti (`X_test.csv`, `y_test.csv`) bu aşamada hiç kullanılmaz.
- **Ortak Dış CV Bölünmeleri:** Tüm 6 model ve 2 `DummyClassifier` referansı **birebir aynı 5-katlı StratifiedKFold dış bölünmelerini** (`SEEDS.outer_cv_seed = 42`) kullanır.
- **İç CV Hiperparametre ve Model Ailesi Seçimi:**
  - Her dış eğitim katmanında (`n ≈ 8.667`), `GridSearchCV` ile `inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=142)` (istenirse 5-katlı) üzerinden **Macro F1** metriğine göre en iyi hiperparametreler seçilir.
  - **Seçim Yanlılığının Önlenmesi:** Farklı CV tohumları tek başına seçim yanlılığını ortadan kaldırmaz. Bu nedenle model ailesi seçimi de (`argmax` iç CV `best_score_`) her dış fold'un **iç CV sonuçlarına göre** yapılır ve seçilen şampiyon model o dış fold'un doğrulama diliminde değerlendirilir (`nested_model_selection`).
- **Ön İşleme İzolasyonu:** Tüm öğrenilebilir dönüşümler (`StandardScaler`) `Pipeline` içindedir.

### 2.1. Adil Hiperparametre Arama Bütçeleri (9–16 Kombinasyon / Model)

| Model | Pipeline | Hiperparametre Izgarası | Kombinasyon Sayısı |
|---|---|---|---:|
| `Dummy (Stratified)` | `DummyClassifier(strategy="stratified")` | Referans (arama yok) | 1 |
| `Dummy (Most Frequent)` | `DummyClassifier(strategy="most_frequent")` | Referans (arama yok) | 1 |
| `GaussianNB` | `StandardScaler → GaussianNB` | `var_smoothing`: `logspace(-11, -3, 9)` | 9 |
| `KNN` | `StandardScaler → KNeighborsClassifier` | `n_neighbors`: `[3,5,7,11,15,21]`, `weights`: `["uniform","distance"]` | 12 |
| `Decision Tree` | `DecisionTreeClassifier` | `max_depth`: `[6,10,15,None]`, `min_samples_leaf`: `[1,3,5,10]` | 16 |
| `SVM` | `StandardScaler → SVC(kernel="rbf")` | `C`: `[0.1,1.0,10.0,50.0]`, `gamma`: `["scale",0.01,0.1]` | 12 |
| `Random Forest` | `RandomForestClassifier` | `n_estimators`: `[100,300]`, `max_depth`: `[12,20,None]`, `min_samples_leaf`: `[1,3]` | 12 |
| `MLP` | `StandardScaler → MLPClassifier(early_stopping=True)` | `hidden_layer_sizes`: `[(64,),(100,),(128,64)]`, `alpha`: `[1e-4,1e-3]`, `learning_rate_init`: `[1e-3,3e-3]` | 12 |
| **Toplam (6 Ana Model)** | — | — | **73** |

---

## 3. Değerlendirme Metrikleri (`B-06`)

Veri setinde **6,79:1** sınıf dengesizliği (`DERMASON: 3.546` vs `BOMBAY: 522`) bulunduğundan, tüm sınıflara eşit ağırlık veren **Macro F1** birincil değerlendirme metriği olarak belirlenmiştir. Her model ve her dış CV katmanı için şu metrikler kaydedilir:
- `Macro F1` *(birincil)*, `Weighted F1`, `Accuracy`, `Balanced Accuracy`, `Macro Precision`, `Macro Recall`
- 7 sınıfın tamamı için sınıf bazlı `Precision`, `Recall`, `F1` ve `support`
- `fit_time_sec` (eğitim süresi) ve `predict_time_sec` (tahmin süresi)
- Dış CV **ortalama (`mean`)** ve **standart sapma (`std`)**

---

## 4. Dermason–Sıra İçin Gruplanmış Permutation Importance (`B-10`)

Tekli permutation importance, $|r| > 0.99$ olan kolinear gruplarda (`Area`–`ConvexArea`–`EquivDiameter`, `Compactness`–`ShapeFactor3`–`AspectRation`–`Eccentricity`) bireysel önemleri yapay olarak bastırır.

- **Yöntem (`src/dry_bean/grouped_importance.py`):**
  1. Her CV katmanında **yalnızca ilgili eğitim katmanı (`X_tr_fold`)** üzerinde Spearman sıra korelasyon matrisi hesaplanır (monotonik dönüşümlere duyarsızdır).
  2. Mesafe matrisi $d_{ij} = 1 - |\rho_s(X_i, X_j)|$ üzerinde ortalama bağlantılı hiyerarşik kümeleme (`average linkage`, eşik $|\rho_s| \ge 0.90$) ile kolinear özellik grupları oluşturulur.
  3. Doğrulama katmanında (`X_va_fold`) her grubun tüm sütunları **aynı satır permütasyon indeksiyle birlikte** karıştırılarak (grup içi yapı korunarak) `Macro F1` düşüşü ölçülür.

---

## 5. Merkezi Rastgelelik Tohumları (`src/dry_bean/config.py`)

| Sabit | Değer | Kullanım Yeri |
|---|---:|---|
| `GLOBAL_SEED` | `42` | Genel proje referans tohumu |
| `SEEDS.outer_cv_seed` | `42` | Ortak dış StratifiedKFold bölünmeleri |
| `SEEDS.inner_cv_seed` | `142` | İç GridSearchCV bölünmeleri |
| `SEEDS.model_seed` | `42` | `DecisionTree`, `RandomForest`, `MLP` |
| `SEEDS.dummy_seed` | `42` | `DummyClassifier(strategy="stratified")` |
| `SEEDS.grouped_perm_cv_seed` | `42` | Gruplanmış permutation importance CV |
| `SEEDS.grouped_perm_repeat_seed` | `42` | Permütasyon tekrar üreteci (`np.random.default_rng`) |

---

## 6. Bilimsel Kısıt: Tarihsel Test Seti Maruziyeti

Projenin önceki geliştirme iterasyonlarında nihai test seti (`X_test.csv`) üzerinde 6 model değerlendirilmiş ve eski NB04 sürümü `dry_bean_clean.csv` üzerinden test örneklerini de içeren analizler yapmıştır. Bu nedenle mevcut `X_test` tarihsel olarak maruz kalmış bir bölünmedir ve yeni bir rastgele bölünme geçmişteki veri kullanımını tamamen ortadan kaldırmaz. Bu kısıt nedeniyle genelleme performansının birincil kanıtı olarak **Nested Stratified CV** sonuçları sunulmalı, nihai test seti yalnızca en sonda tek seferlik ek doğrulama olarak raporlanmalıdır.
