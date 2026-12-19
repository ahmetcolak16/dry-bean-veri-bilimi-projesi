# Üçüncü Taraf Lisans Bildirimleri (Third-Party Notices)

Bu belge, projede kullanılan **üçüncü taraf veri seti** ve **açık kaynak Python bağımlılıklarının** lisans bilgilerini listeler. Bu bileşenlerin lisansları, projenin kendi kodlarının lisansından tamamen ayrıdır.

---

## 1. Proje Kodunun Kendi Lisans Durumu

Bu depodaki özgün kodlar, notebooklar, testler ve proje dokümantasyonu ortak yazarların (bkz. [`AUTHORS.md`](AUTHORS.md)) yazılı onayıyla **MIT Lisansı** (`Copyright (c) 2026 Ahmet Çolak and Gürhan Boğaz`, bkz. [`LICENSE`](LICENSE)) altında lisanslanmıştır. MIT Lisansı yalnızca proje ekibine ait özgün materyalleri kapsar; üçüncü taraf veri kümesi, akademik referanslar ve Python bağımlılıkları kendi lisanslarına tabidir.

---

## 2. Üçüncü Taraf Veri Seti

- **Dry Bean Dataset (UCI Machine Learning Repository, ID: 602)**
  - **Oluşturucular:** Murat Köklü, İlker Ali Özkan (2020)
  - **DOI:** [https://doi.org/10.24432/C50S4B](https://doi.org/10.24432/C50S4B)
  - **Lisans:** `CC BY 4.0` ([https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/))
  - **Ayrıntılar ve değişiklik bildirimi:** [`data/DATA_LICENSE.md`](data/DATA_LICENSE.md)

---

## 3. Doğrudan Python Bağımlılıkları (`requirements.txt`)

Bu proje, üçüncü taraf Python kütüphanelerini kaynak kod içine kopyalamaz; kullanıcı ortamında paket yöneticisi (`pip`) aracılığıyla kurulmasını gerektirir. Aşağıdaki lisanslar, denetim ortamındaki kurulu paket meta verilerinden (`importlib.metadata`) doğrulanmıştır:

| Paket | Doğrulanan Lisans |
|---|---|
| `pandas` | BSD-3-Clause |
| `numpy` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| `matplotlib` | Matplotlib License (PSF tabanlı, izin verici) |
| `seaborn` | BSD-3-Clause |
| `scikit-learn` | BSD-3-Clause |
| `openpyxl` | MIT |
| `jupyter` | BSD-3-Clause |
| `ipykernel` | BSD-3-Clause |

---

## 4. Dolaylı (Transitive) Python Bağımlılıkları Özeti

`requirements.txt` dosyasındaki 8 doğrudan paketin çözümlenen bağımlılık ağacında (denetim ortamı: Windows, Python 3.14) toplam **96 kurulu dolaylı paket** ve **8 platform/Python sürümü koşulsal (kurulu olmayan) paket** tespit edilmiştir:

- **İzin verici lisanslar (95 kurulu dolaylı paket):**
  - BSD (2-Clause / 3-Clause) — ör. `scipy`, `joblib`, `threadpoolctl`, `contourpy`, `cycler`, `kiwisolver`, `ipython`, `jupyterlab`, `notebook`, `nbconvert`, `pyzmq`, `Jinja2`, `Pygments`, `matplotlib-inline`
  - MIT / MIT-CMU — ör. `pillow` (`MIT-CMU`), `fonttools`, `pyparsing`, `PyYAML`, `et_xmlfile`, `jsonschema`, `urllib3`, `anyio`, `beautifulsoup4`
  - Apache-2.0 — ör. `requests`, `tornado`, `bleach`, `asttokens`, `json5`, `tzdata`, `websocket-client`
  - PSF-2.0 — ör. `defusedxml`, `typing_extensions`
  - Çift / karma izin verici (BSD + Apache-2.0) — `packaging`, `prometheus_client`, `python-dateutil`
- **Zayıf dosya-düzeyi copyleft (1 kurulu dolaylı paket):**
  - `certifi` — **Mozilla Public License 2.0 (`MPL-2.0`)** (`jupyter` → `jupyterlab_server` → `requests` → `certifi`). MPL-2.0 dosya düzeyindedir ve paket bu depoda kopyalanıp dağıtılmadığı için proje kodlarıyla uyumludur.
- **Güçlü copyleft (`GPL` / `LGPL` / `AGPL`):** Kurulu bağımlılık ağacında **0 paket** tespit edilmiştir.
- **Ortam koşulsal bağımlılıklar (8 paket — denetim ortamında kurulu değil):**
  - `appnope`, `exceptiongroup`, `importlib-metadata`, `overrides`, `pexpect`, `ptyprocess`, `pytz`, `tomli`. Bu paketler işletim sistemi veya eski Python sürümü koşullarına bağlı olduğundan yerel ortamda kurulmamıştır; farklı platformlarda lockfile oluşturulduğunda lisans taraması tekrarlanmalıdır.

---

## 5. Akademik Referanslar

Projede atıf yapılan yedi akademik çalışmanın bibliyografik bilgileri, resmi bağlantıları ve lisans durumları [`docs/REFERENCES.md`](docs/REFERENCES.md) dosyasında listelenmiştir. Üçüncü taraf makale PDF'leri bu depoda dağıtılmamaktadır.
