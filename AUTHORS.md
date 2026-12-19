# Yazarlar ve Katkıda Bulunanlar (Authors & Contributors)

Bu proje, Gazi Üniversitesi Teknoloji Fakültesi Bilgisayar Mühendisliği Bölümü kapsamında iki kişilik ekip çalışması olarak başlatılmış ortak bir veri bilimi ve makine öğrenmesi çalışmasıdır.

---

## Ortak Proje Sahipleri

- **Ahmet Çolak**
- **Gürhan Boğaz**

---

## Doğrulanabilen Proje Katkı Yapısı

Projenin orijinal iki kişilik iş bölümü planı doğrultusunda çalışma aşağıdaki bileşenlere ayrılmıştır:

- **Ortak Veri Hazırlama ve Sonuç Birleştirme:**
  - `notebooks/00_veri_hazirlama_ortak.ipynb` (ortak veri temizleme, eğitim/test ayrımı ve ölçekleme)
  - `notebooks/03_sonuclari_birlestirme.ipynb` (model sonuçlarının ortak formatta birleştirilmesi)
- **Modelleme Modülü 1 (`notebooks/01_kisi1_modeller.ipynb`):**
  - KNN, Decision Tree ve Gaussian Naive Bayes modellerinin eğitimi ve değerlendirilmesi
- **Modelleme Modülü 2 (`notebooks/02_kisi2_modeller.ipynb`):**
  - SVM, Random Forest ve YSA (MLPClassifier) modellerinin eğitimi ve değerlendirilmesi
- **Özellik Mühendisliği ve Dermason–Sıra Analizi (`notebooks/04_ozellik_muhendisligi_ve_dermason_sira_analizi.ipynb`):**
  - İkili sınıf karışıklığı incelemesi, özellik mühendisliği, tekrarlı çapraz doğrulama, eşik optimizasyonu ve permutation importance analizleri
- **Akademik Raporlama:**
  - Projenin akademik makale çalışması Ahmet Çolak ve Gürhan Boğaz tarafından ortak hazırlanmıştır (orijinal `.docx` belgeleri kişisel verilerin korunması amacıyla depo dışında arşivlenmiştir).

> **Not:** `Kişi 1` / `Kişi 2` modüllerinin ve `04_ozellik_muhendisligi_ve_dermason_sira_analizi.ipynb` dosyasının bireysel yazar eşleştirmeleri, ortak yazarların teyidi sonrasında detaylandırılabilir.

---

## Telif ve Lisanslama Durumu

Proje kodları ve belgeleri **Ahmet Çolak** ve **Gürhan Boğaz** ortak sahipliğindedir. Ortak yazar Gürhan Boğaz'ın onayı alınmış olup bu depodaki özgün kodlar, notebooklar, testler ve dokümantasyon **MIT Lisansı** altında yayımlanmaktadır (bkz. [`LICENSE`](LICENSE)).

- **Proje Kodları ve Özgün İçerikler:** MIT Lisansı — `Copyright (c) 2026 Ahmet Çolak and Gürhan Boğaz`
- **Veri Kümesi (`data/`):** Üçüncü taraf UCI Dry Bean Dataset — **CC BY 4.0** (MIT kapsamı dışındadır; bkz. [`data/DATA_LICENSE.md`](data/DATA_LICENSE.md))
- **Bağımlılıklar ve Referanslar:** İlgili üçüncü taraf lisanslarına tabidir (bkz. [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) ve [`docs/REFERENCES.md`](docs/REFERENCES.md))
