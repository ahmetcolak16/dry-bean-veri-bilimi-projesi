# Veri Seti Lisansı, Kaynak Atfı ve Değişiklik Bildirimi

Bu klasörde yer alan ham veri seti ve ondan türetilen tüm veri dosyaları **üçüncü taraf bir veri setine** dayanmaktadır ve proje kaynak kodlarının lisansından ayrı olarak **Creative Commons Attribution 4.0 International (CC BY 4.0)** lisansı altında tutulur.

---

## 1. Resmi Kaynak ve Lisans

- **Veri Seti Adı:** Dry Bean Dataset (UCI Dataset ID: `602`)
- **Oluşturucular:** Murat Köklü ve İlker Ali Özkan (Selçuk Üniversitesi)
- **Resmi Depo:** UCI Machine Learning Repository — [https://archive.ics.uci.edu/dataset/602/dry+bean+dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- **DOI:** [https://doi.org/10.24432/C50S4B](https://doi.org/10.24432/C50S4B)
- **Lisans:** **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**
- **Lisans Tam Metni:** [https://creativecommons.org/licenses/by/4.0/legalcode](https://creativecommons.org/licenses/by/4.0/legalcode)

---

## 2. Zorunlu Atıf Bilgileri

Bu veri setini veya bu depodaki türetilmiş veri dosyalarını kullanan herkes aşağıdaki kaynaklara uygun biçimde atıf yapmalıdır:

- **Veri Seti Atfı:**
  > Dry Bean [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C50S4B

- **Kaynak Makale Atfı:**
  > Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. https://doi.org/10.1016/j.compag.2020.105507

---

## 3. Türetilmiş Veri Dosyalarında Yapılan Değişiklikler (`CC BY 4.0` Gereği)

Orijinal ham veri dosyası (`data/Dry_Bean_Dataset.xlsx`, `13.611` satır × `17` sütun) değiştirilmeden saklanmaktadır. `notebooks/00_veri_hazirlama_ortak.ipynb` akışı tarafından üretilen aşağıdaki türetilmiş dosyalarda şu işlemler uygulanmıştır:

1. **Tekrarlı Kayıtların Kaldırılması (`data/dry_bean_clean.csv`):**
   - Ham veri setinde tespit edilen **68 birebir tekrarlı satır** (tamamı `HOROZ` sınıfında) `drop_duplicates()` ile kaldırılmış ve satır sayısı `13.611` → `13.543` olmuştur.
   - Eksik değer bulunmadığından (`0` eksik değer) herhangi bir doldurma (imputation) yapılmamıştır.
2. **Eğitim / Test Ayrımı (`data/X_train.csv`, `data/X_test.csv`, `data/y_train.csv`, `data/y_test.csv`):**
   - Temizlenmiş veri seti `Class` hedef değişkenine göre `%80` eğitim (`10.834` satır) ve `%20` test (`2.709` satır) olarak `stratify=y` ve `random_state=42` ile bölünmüştür.
3. **Ölçekleme (`data/X_train_scaled.csv`, `data/X_test_scaled.csv`):**
   - `scikit-learn` `StandardScaler` yalnızca `X_train` üzerinde eğitilmiş (`fit_transform`), öğrenilen ortalama ve standart sapma parametreleri `X_test` üzerine uygulanmıştır (`transform`).
4. **Okunabilir Excel Kopyaları (`readable_data/*_okunabilir.xlsx`):**
   - Yukarıdaki temizlenmiş, bölünmüş ve ölçeklenmiş tabloların insan incelemesine yönelik `.xlsx` formatına aktarılmış kopyalarıdır.

---

## 4. Lisans Ayrımı

Bu klasördeki ham ve türetilmiş veri dosyaları `CC BY 4.0` lisansına tabidir ve proje kodları için ileride seçilebilecek açık kaynak yazılım lisansları (ör. MIT) kapsamında yeniden lisanslanamaz.
