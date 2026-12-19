# Dry Bean Projesi — Kapsamlı Kişisel Öğrenme ve Mülakat Rehberi

Bu rehber, Dry Bean projesinin ham akademik halinden bilimsel olarak güvenilir ve üretime hazır bir makine öğrenmesi portföy projesine dönüşümündeki **her kavramı, matematiksel temeli, yazılım kararını ve deney sonucunu** sıfırdan başlayarak öğretmek amacıyla hazırlanmıştır. Her bölümde; teori, neden kullanıldığı, projedeki karşılığı, gerçek sonuçlar, küçük örnek ve teknik mülakat soruları yer alır.

---

## 1. Projenin Başlangıçtaki Sorunları ve Neden Sorun Oldukları

### Teori ve Sorun Özeti
İlk denetimde proje **41 / 100** puan almıştı. Bunun temel nedenleri model başarısının düşük olması değil, **metodolojik güvenilirlik ve mühendislik açıklarıydı**:

1. **Veri sızıntısı (Data Leakage):** Ölçekleme, özellik seçimi veya eşik ayarlaması test verisi ya da tüm eğitim verisi üzerinde yapıldığında modelin gerçek genelleme gücü olduğundan yüksek görünür.
2. **Test setinin model geliştirmede kullanılması:** Eski notebooklarda `X_test` birden fazla karar sürecine dahil edilmişti. Test seti yalnızca *en sonda bir kez* kullanılmalıdır.
3. **Adaletsiz model karşılaştırması:** Bazı modeller ölçeklenmiş veriyle, bazıları ham veriyle ve farklı ayar bütçeleriyle değerlendirilmişti. Özellikle `GaussianNB` ölçekleme hatasından dolayı yapay olarak geride kalmıştı.
4. **Tekrarlı kayıt ve yerel dosya yolları:** `68` tekrarlı kayıt bölünme öncesi temizlenmeliydi ve kodlarda kişisel Windows yolları vardı.
5. **Lisans ve telif riski:** Telifli 7 akademik PDF ve kişisel bilgi içeren 2 Word raporu doğrudan depodaydı.

### Projedeki Karşılığı
- Tüm düzeltmeler `src/dry_bean/` modüllerine taşındı; telifli ve eski dosyalar depo dışındaki arşive alındı.
- Başlangıç denetim bulguları **41 / 100 → 90 / 100** puan sıçramasıyla giderildi.

### Mülakat Sorusu
- *"Accuracy'si %95 olan bir modeli neden reddedersin?"* → Veri sızıntısı, sınıf dengesizliği, tekrarlı kayıtlar, test setinin ayarlamada kullanılması veya baseline'a göre anlamlı fark olmaması nedeniyle.

---

## 2. Veri Hazırlama ve Veri Sızıntısı

### Teori
**Veri sızıntısı (Data Leakage)**, eğitim aşamasında gerçek hayatta erişilemeyecek bilgilerin (test istatistikleri, gelecek bilgisi, kopya satırlar) modele sızmasıdır.

- **Deduplication (Tekrar temizleme):** Ham veride `13.611` satır varken `68` birebir kopya (HOROZ) vardı. Kopyalar bölünme *öncesinde* silinmezse aynı örnek hem eğitimde hem testte yer alır (ezber ödüllendirilir).
- **Stratified Split:** Sınıf oranlarını eğitim (%80) ve test (%20) kümelerinde korur. Örneğin `BOMBAY` küçük bir sınıf olduğundan rastgele bölmede oran bozulabilir.
- **Fit/Transform ayrımı:** `StandardScaler`, ortalama ($\mu$) ve standart sapmayı ($\sigma$) **yalnızca eğitim verisinden** hesaplamalı (`fit_transform(X_train)`), teste sadece uygulamalıdır (`transform(X_test)`).

### Projedeki Dosya ve Fonksiyonlar
- `src/dry_bean/data_prep.py` → `prepare_dry_bean_data()`
- `tests/test_data_leakage_and_isolation.py` → kesişimsizlik ve ölçekleyici izolasyon testleri

### Gerçek Sonuç
- Ham: `13.611` → Temiz: `13.543` (`-68` tekrar) → Eğitim: `10.834`, Test: `2.709`.
- Eğitim ve test kesişimi: **0 satır**.

### Küçük Örnek
```python
# YANLIŞ (sızıntı): scaler.fit(X_tum_veri) -> test istatistikleri eğitime sızar
# DOĞRU:
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### Mülakat Sorusu
- *"Stratified splitting ne zaman normal rastgele bölmeye göre kritiktir?"* → Sınıf dengesizliği veya küçük azınlık sınıflar olduğunda (Dry Bean'de `BOMBAY` en küçük, `DERMASON` en büyük sınıftır).

---

## 3. Altı Makine Öğrenmesi Algoritmasının Matematiksel Temelleri

Projede `src/dry_bean/config.py` (`build_model_pipelines`) içinde altı model ailesi karşılaştırıldı:

1. **SVM (RBF çekirdeği):** Sınıfları maksimum marjla ayıran hiperdüzlem arar. RBF çekirdeği: $K(x, x') = \exp(-\gamma \|x - x'\|^2)$. `C` hata cezasını, `gamma` etki yarıçapını kontrol eder. **5×5 Nested CV Macro F1:** `0.9423 ± 0.0051`.
2. **MLP (Yapay Sinir Ağı):** Katmanlı doğrusal dönüşüm + doğrusal olmayan aktivasyon ($h = \text{ReLU}(Wx + b)$). Ağırlıklar backpropagation ve `alpha` ($L_2$ düzenlileştirme) ile öğrenilir. **Macro F1:** `0.9392 ± 0.0055`.
3. **KNN (K-En Yakın Komşu):** Parametrik olmayan, tembel öğrenen (lazy learner) yöntemdir; test noktasının Öklid uzaklığıyla en yakın `k` komşusunun oyuna bakar. Mesafe tabanlı olduğu için ölçekleme şarttır. **Macro F1:** `0.9365 ± 0.0053`.
4. **Random Forest:** Birbirinden farklı veri alt kümeleri (bagging) ve rastgele özellik alt kümeleriyle eğitilmiş karar ağaçlarının çoğunluk oylamasıdır; varyansı düşürür. **Macro F1:** `0.9364 ± 0.0063`.
5. **Decision Tree:** Özellik eksenlerine dik eşiklerle Gini safsızlığını ($1 - \sum p_k^2$) en çok azaltan bölünmeleri seçer. `max_depth` ve `min_samples_leaf` ezberi önler. **Macro F1:** `0.9232 ± 0.0075`.
6. **Gaussian Naive Bayes:** Bayes teoremini ($P(y|x) \propto P(y)\prod_j P(x_j|y)$) özelliklerin koşullu bağımsız ve Gauss dağılımlı olduğu varsayımıyla uygular. **Macro F1 (ölçekli):** `0.9066 ± 0.0071`.

### Küçük Örnek
`Area` (20.000–250.000) ile `ShapeFactor2` (0.001–0.004) aynı modelde mesafe hesabına girerse ölçekleme olmadan `Area` tüm uzaklığı tek başına belirler.

### Mülakat Sorusu
- *"Tree tabanlı modeller neden StandardScaler'a ihtiyaç duymazken SVM ve KNN duyar?"* → Ağaçlar tek boyutlu sıralamaya (`x_j <= t`) bakar; monotonik ölçekleme bölünme sırasını değiştirmez. SVM/KNN doğrudan mesafe ve iç çarpım kullanır.

---

## 4. GaussianNB Ölçekleme Sorunu ve Elde Edilen İyileşme

### Teori
Çoğu kişi "Naive Bayes ölçeklemeye ihtiyaç duymaz" sanır. Ancak `scikit-learn`'ün `GaussianNB` sınıfında sayısal kararlılık için **bütün özelliklerin varyansına tek bir ortak sabit** eklenir:

$$\sigma_{jk}^2 \leftarrow \sigma_{jk}^2 + \text{var\_smoothing} \times \max_{m}(\text{Var}(X_m))$$

### Neden Sorun Oldu?
Ham Dry Bean verisinde `Area` sütununun varyansı $10^8$ mertebesindeyken `ShapeFactor2` varyansı $10^{-7}$ mertebesindedir. Varsayılan `var_smoothing=1e-9` değeri dev `Area` varyansıyla çarpıldığında ($10^{-1}$) küçük ölçekli `ShapeFactor` özelliklerinin gerçek varyansını tamamen ezer ve bu özellikleri sınıflandırmada körleştirir.

### Projedeki Çözüm ve Sonuç
- `src/dry_bean/config.py` ve `docs/EVALUATION_METHODOLOGY.md`: `GaussianNB` önüne `StandardScaler()` eklendi.
- Tüm özelliklerin varyansı `1.0` düzeyine indiği için `var_smoothing` her özelliğe adil uygulandı.
- **Sonuç:** Ölçeklenmiş `GaussianNB` 5×5 Nested CV Macro F1 değeri **`0.9066 ± 0.0071`** oldu.

### Mülakat Sorusu
- *"Teoride ölçekten bağımsız bir algoritma pratikte neden ölçeklemeden etkilenebilir?"* → Sayısal kararlılık sabitleri (`var_smoothing`, düzenlileştirme terimleri) veya gradyan inişi adım boyları özellik ölçeğine bağlı olabilir.

---

## 5. Cross-Validation ve Nested CV

### Teori
- **K-Fold Stratified CV:** Eğitim verisini sınıf oranlarını koruyarak `K` parçaya böler; her parça sırayla doğrulama kümesi olur.
- **Nested Stratified CV (İç içe çapraz doğrulama):**
  - **Dış döngü (5 fold):** Modelin *genelleme performansını* tarafsız ölçer.
  - **İç döngü (5 fold):** Her dış fold'un eğitim kısmında *hiperparametre ve model seçimini* yapar.

### Neden Kullanıldı?
Tek bir CV döngüsünde hem hiperparametre seçip hem aynı CV skorunu "nihai performans" diye raporlamak **iyimser seçim yanlılığı (optimistic bias)** yaratır.

### Projedeki Dosya ve Fonksiyonlar
- `src/dry_bean/evaluation.py` → `generate_shared_outer_splits()`, `run_nested_cv_benchmark()`
- `src/dry_bean/run_nested_cv.py`

### Gerçek Sonuç
- Tüm modeller **birebir aynı 5 dış fold** üzerinde yarıştı (`X_train`, `n=10.834`).
- `SVM (RBF)`: **`0.9423 ± 0.0051`** (birinci sırada).

### Mülakat Sorusu
- *"Nested CV'de dış fold sayısı 5, iç fold sayısı 5 ise bir model kaç kez eğitilir?"* → Her hiperparametre kombinasyonu için $5 \times 5 = 25$ iç eğitim + en iyi kombinasyon için $5$ dış refit.

---

## 6. Hiperparametre Optimizasyonu

### Teori
**Parametreler** eğitimde veriden öğrenilir (ör. MLP ağırlıkları, SVM destek vektörleri). **Hiperparametreler** eğitimden önce bizim belirlediğimiz ayarlardır (ör. `C`, `gamma`, `n_neighbors`, `max_depth`).

### Projedeki Uygulama
- `src/dry_bean/config.py` → `MODEL_SEARCH_GRIDS`: Her model ailesi için dengeli arama ızgaraları ve merkezi rastgelelik tohumları (`SEEDS`) tanımlandı.
- Birincil seçim metriği: `scoring="f1_macro"`.
- Nihai model için `X_train` üzerinde 5-katlı Stratified CV **`C=10.0, gamma="scale"`** seçti.

### Mülakat Sorusu
- *"GridSearchCV ile `C` değerini neden logaritmik ölçekte (0.1, 1, 10, 50) ararız?"* → Düzenlileştirme parametreleri doğrusal değil çarpan etkisiyle davranır.

---

## 7. Sınıflandırma Değerlendirme Metrikleri

### Teori
- **Accuracy:** $\frac{\text{Doğru}}{\text{Toplam}}$. Dengesiz sınıflarda yanıltıcı olabilir.
- **Precision:** Pozitif dediklerimizin kaçı gerçekten pozitif? ($\frac{TP}{TP+FP}$)
- **Recall:** Gerçek pozitiflerin kaçını yakaladık? ($\frac{TP}{TP+FN}$)
- **F1-score:** Precision ve Recall'un harmonik ortalaması: $\frac{2PR}{P+R}$.
- **Macro F1:** Her sınıfın F1'ini **eşit ağırlıkla** ortalar (`BOMBAY` ve `DERMASON` eşit sayılır). Projenin **birincil metriğidir**.
- **Weighted F1:** Her sınıfı örnek sayısına göre ağırlıklandırır.
- **Balanced Accuracy:** Sınıf bazlı Recall değerlerinin ortalamasıdır.

### Gerçek Sonuç (Nihai Test Seti, `n = 2.709`)
- **Macro F1:** `0.9347` | **Weighted F1:** `0.9236` | **Accuracy:** `0.9236` | **Balanced Accuracy:** `0.9340`.
- En kolay sınıf: `BOMBAY` (`F1 = 1.0000`). En zor sınıf: `SIRA` (`F1 = 0.8718`).

### Mülakat Sorusu
- *"Macro F1 neden Weighted F1'den farklı bilgi verir?"* → Weighted F1 büyük sınıfların başarısına baskındır; Macro F1 küçük ama kritik sınıflardaki zayıflığı gizlemez.

---

## 8. Permutation Importance ve Kolinearite

### Teori
**Permutation Importance**, bir özelliğin değerlerini doğrulama kümesinde rastgele karıştırıp model skorundaki düşüşü ölçer. Düşüş ne kadar büyükse model o özelliğe o kadar bağımlıdır.

**Kolinearite sorunu:** `Area` ve `ConvexArea` gibi birbirine $\rho > 0.99$ bağlı iki özellikten yalnızca *biri* karıştırılırsa model diğerinden bilgiyi okumaya devam eder ve ikisi de "önemsiz" görünebilir.

### Projedeki Çözüm ve Sonuç
- `src/dry_bean/grouped_importance.py`: Yalnızca eğitim verisinden Spearman korelasyonu ($|\rho| \ge 0.90$) ile kümeleme yapılıp **özellik grupları birlikte karıştırıldı**.
- **7 özellikli boyut kümesi** (`Area, Perimeter, MajorAxisLength, MinorAxisLength, ConvexArea, EquivDiameter, ShapeFactor1`): **`0.3574 ± 0.0043`** Macro F1 düşüşü.
- **`roundness`**: **`0.0497 ± 0.0043`**.

### Mülakat Sorusu
- *"Korelasyonlu iki özelliği aynı anda permüte etmek neyi düzeltir?"* → Modelin yedek (kopya) özellikten sızıntı alarak özelliği önemsiz göstermesini engeller.

---

## 9. Feature Engineering

### Teori
Ham özelliklerden problemi daha iyi ayıran oran, fark veya geometrik türevler üretmektir (ör. alan/çevre ilişkileri, eksen oranları).

### Projedeki Kullanım ve Sonuç
- `src/dry_bean/dermason_sira.py` → Dermason–Sıra için özel `FeatureEngineeringTransformer` (tamamen fold içinde fit).
- **Sonuç (5 tohum × 5 fold):**
  - İkili Dermason–Sıra: **Δ Macro F1 = `-0.0013`** (`p_Holm = 0.8230`).
  - 7 Sınıflı: **Δ Macro F1 = `+0.0002`** (`p_Holm = 1.0000`).
- **Ders:** Morfolojik olarak türetilen oranlar mevcut özelliklerle yüksek kolinearite taşıdığında SVM (RBF) gibi doğrusal olmayan çekirdekli modeller zaten bu ilişkileri öğrenebilir.

---

## 10. Boundary Cleaning (Sınır Temizliği)

### Teori
Sınıf sınırındaki gürültülü veya komşularıyla çelişen **eğitim** örneklerini (ör. Tomek/ENN benzeri mantıkla) eğitim kümesinden sertçe çıkarmaktır.

### Kritik Kural
**Doğrulama ve test örnekleri ASLA silinmez.** Yalnızca eğitim fold'undan temizlik yapılır.

### Projedeki Sonuç
- İkili: **Δ Macro F1 = `-0.0011`** (`p_Holm = 0.8230`).
- 7 Sınıflı: **Δ Macro F1 = `-0.0000`** (`p_Holm = 1.0000`).
- **Yorum:** Dermason–Sıra arasındaki örtüşme etiket gürültüsünden çok gerçek biyolojik/geometrik benzerliktir; zor örnekleri silmek sınırı bozabilmektedir.

---

## 11. Ambiguous Suppression (Belirsiz Örnek Bastırma)

### Teori
Belirsiz eğitim örneklerini tamamen silmek yerine onlara daha düşük örnek ağırlığı (`sample_weight < 1.0`) vererek modelin karar sınırını aşırı zorlamalarını azaltmayı amaçlar.

### Projedeki Sonuç
- İkili: **Δ Macro F1 = `-0.0016`** (`p_Holm = 0.8230`).
- 7 Sınıflı: **Δ Macro F1 = `-0.0007`** (`p_Holm = 1.0000`).

### Mülakat Sorusu
- *"Hard removal ile soft downweighting arasındaki fark nedir?"* → Hard removal bilgi kaybı riski taşır; soft downweighting örneği tutar ancak kayıp fonksiyonundaki etkisini küçültür.

---

## 12. Threshold Tuning (Eşik Optimizasyonu)

### Teori
Varsayılan sınıflandırma eşiği ikili durumda `0` karar skorudur. Precision/Recall veya F1 hedefi için eşik iç CV üzerinde kaydırılabilir.

### Projedeki Sonuç
- Nested CV içinde öğrenilen eşik ayarlaması:
  - İkili: **Δ Macro F1 = `-0.0018`** (`p_Holm = 0.8230`).
  - 7 Sınıflı: **Δ Macro F1 = `-0.0000`** (`p_Holm = 1.0000`).
- **Ders:** Eşik ayarını dış doğrulama/test setinde yaparsanız yapay artış görürsünüz; dürüst biçimde iç CV'de seçildiğinde kazanç genellemedi.

---

## 13. Multiseed Değerlendirmesi ve İstatistiksel Testler

### Teori
Tek bir rastgele bölünmeden (`seed=42`) çıkan `0.001` fark şans eseri olabilir. Bu yüzden deneyler **5 farklı tohum (`42, 52, 62, 72, 82`) × 5 dış fold = 25 eşleştirilmiş ölçüm** üzerinde tekrarlandı.

**Nadeau–Bengio düzeltmeli *t*-testi:** Standart eşleştirilmiş *t*-testi CV fold'larının bağımsız olduğunu varsayar; oysa fold'ların eğitim verileri büyük ölçüde örtüşür. Nadeau–Bengio düzeltmesi bu korelasyonu hesaba katarak yalancı anlamlılığı önler.

**Holm–Bonferroni düzeltmesi:** Aynı anda 4 yöntem karşılaştırıldığında en az birinin şans eseri "anlamlı" çıkma ihtimali artar (çoklu karşılaştırma sorunu). `p_Holm` bu riski kontrol eder.

### Projedeki Dosya
- `src/dry_bean/dermason_sira.py` → `nadeau_bengio_corrected_ttest()`, `holm_bonferroni_adjust()`
- Tüm müdahalelerde `p_Holm ≥ 0.8230` (anlamlılık eşiği `0.05` çok altında değil, çok üstünde!).

### Mülakat Sorusu
- *"Neden CV fold sonuçlarında standart t-testi yerine Nadeau–Bengio düzeltmeli test tercih edilir?"* → Fold'lar aynı veri setini paylaştığı için bağımsız değildir; standart t-testi varyansı düşük tahmin edip Tip-I hata oranını şişirir.

---

## 14. Selective Prediction (Seçici Tahmin / Abstention)

### Teori
Model yüksek güven duymadığı (karar marjı `< τ`) örneklerde **tahminden kaçınır (abstain)** ve bunları örneğin insan uzmanına yönlendirir. İki temel metrik vardır:
- **Coverage (Kapsam):** Tahmin yapılan örneklerin oranı.
- **Selective Risk:** Tahmin *yapılan* örneklerdeki hata oranı (`1 - covered_accuracy`).

### Gerçek Sonuç (`τ = 1.0`)
- **7 sınıflı:** Kapsam `%94,63` (fold başına ~116,4 çekimser) → Risk **`%6,75 → %5,25`**.
- **İkili Dermason–Sıra:** Kapsam `%82,15` → Risk **`%7,03 → %2,16`**.

### Kritik Uyarı
`%97,84` kapsanan doğruluğu **asla** "%97,84 model doğruluğu" diye sunmayın; bu değer örneklerin `%17,85`'i değerlendirme dışı bırakılarak elde edilmiştir.

---

## 15. Nihai SVM Modelinin Çalışma Mantığı

### Kilitli Yapı
- `Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf", C=10.0, gamma="scale"))])`
- Model dosyası: `models/final_svm_rbf.joblib` (`429.95 KB`, SHA-256: `8e78319d5b3e4db696c6c0e3857abd6fc78f9af57bc0b408f55e8bc7758de783`).
- Kilit kaydı: `models/final_svm_lock.json` (test açılmadan önce yazıldı).

### Nasıl Tahmin Yapar?
1. Gelen 16 morfolojik özellik `StandardScaler` ile eğitim ortalaması/SS kullanılarak ölçeklenir.
2. `SVC (RBF)`, çok sınıflı `One-vs-One` destek vektör makineleri üzerinden karar skorlarını hesaplar ve en yüksek oyu alan sınıfı döndürür (`ovr` decision margin ile uyumluluğu doğrulanmıştır).
3. Toplam **207 / 2.709** test hatasının **94'ü (%45,41)** Dermason–Sıra arasındadır.

### Güvenlik Notu
`joblib` dosyaları `pickle` tabanlıdır; yalnızca güvenilir ve SHA-256 doğrulaması yapılmış dosyalar yüklenmelidir.

---

## 16. Python Paketleme, CLI, Otomatik Testler ve CI

### Neden Önemli?
Notebook'lar keşif için iyidir; ancak yeniden kullanılabilir bir portföy projesi paketlenebilir, test edilebilir ve otomatik doğrulanabilir olmalıdır.

- **Paketleme (`pyproject.toml`):** `src/` düzeniyle `dry-bean-classifier` paketi, `requires-python = ">=3.11"` (sabit bağımlılıkların gerçek alt sınırı), `requirements.txt` ve `requirements-dev.txt` ayrımı.
- **CLI (`src/dry_bean/cli.py`):** `dry-bean-predict` komutu toplu CSV ve tek örnek tahmin yapar; sütun sayısı, sayısal tip, `NaN`/`Inf`, pozitiflik ve `[0, 1]` aralık doğrulaması içerir.
- **Veri üretici (`src/dry_bean/data_prep.py`):** `dry-bean-prepare-data` ile ham Excel'den tüm CSV bölmeleri deterministik olarak yeniden üretilir.
- **Testler (`tests/`):** `31` otomatik test → **%96,99 satır**, **%86,73 dal**, **%95,48 birleşik kapsam** (sentetik izole çalıştırıcı testleri dahil).
- **Statik analiz & Güvenlik:** `ruff check src tests` (0 hata) ve `pip-audit` (bilinen güvenlik açığı yok).
- **CI (`.github/workflows/ci.yml`):** Her `push`/`pull_request`'te Python `3.11–3.14` matrisinde kurulum, Ruff, pytest/kapsam, CLI duman testi ve `pip-audit` çalışacak şekilde yapılandırılmıştır (`permissions: contents: read`, `timeout-minutes: 15`).

### Mülakat Sorusu
- *"Bir veri bilimi projesini notebook'tan üretim kalitesinde bir repoya taşırken hangi adımları önceliklendirirsin?"* → Veri sızıntısını ve tekrarlanabilirliği `Pipeline` + merkezi seed ile garantiye almak, çekirdek kodu `src/` modüllerine çıkarmak, `pyproject.toml` ile paketlemek, kritik değişmezlere otomatik test ve CI eklemek.
