# Dry Bean Classification & Error Analysis

[![CI](https://github.com/ahmetcolak16/dry-bean-veri-bilimi-projesi/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmetcolak16/dry-bean-veri-bilimi-projesi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-3776AB.svg)](pyproject.toml)
[![Coverage](https://img.shields.io/badge/Coverage-95.48%25-brightgreen.svg)](tests/)

**English** | [Türkçe](README.tr.md)

A reproducible, scientifically audited multiclass machine learning project on the **UCI Dry Bean Dataset** (`13,611` raw records, `13,543` deduplicated across `7` bean varieties and `16` morphological features). It combines leak-free **5×5 Nested Stratified Cross-Validation**, a **5-seed × 5-fold Dermason–Sıra error-analysis study** (including honest negative results and selective prediction), a locked **final SVM (RBF) evaluation**, and a tested **Python package & CLI**.

> **CI Verification:** Automated checks in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (Ruff, 31 `pytest` tests with ≥85% branch coverage, CLI smoke test, and `pip-audit`) have been verified on **Python 3.11, 3.12, 3.13, and 3.14**.

---

## Project Goals & Research Problem

1. **Fair multiclass benchmarking:** Compare six classical ML families (`SVM`, `MLP`, `KNN`, `Random Forest`, `Decision Tree`, `GaussianNB`) plus two `DummyClassifier` baselines under identical outer folds and leak-free `Pipeline` preprocessing.
2. **Error bottleneck investigation:** Diagnose why **DERMASON** and **SIRA** account for the largest share of classification errors (**45.41%** of final test errors; `94 / 207`).
3. **Rigorous negative-result reporting:** Test four targeted interventions (*Feature Engineering*, *Boundary Cleaning*, *Ambiguous Suppression*, *Threshold Tuning*) across 5 seeds × 5 folds without dropping validation samples or tuning on the outer fold.
4. **Production-ready engineering:** Package the pipeline (`pyproject.toml`), enforce static analysis (`ruff`), test core logic and runners (`31` tests, `95.48%` combined coverage), and ship a validated inference CLI (`dry-bean-predict`).

---

## Dataset Summary

- **Source:** UCI Machine Learning Repository — Dry Bean Dataset (Koklu & Ozkan, 2020; DOI: `10.24432/C50S4B`)
- **License:** CC BY 4.0 (see [`data/DATA_LICENSE.md`](data/DATA_LICENSE.md))
- **Preprocessing:** `68` exact duplicate rows removed *before* splitting → `13,543` unique samples (`10,834` train / `2,709` stratified held-out test, `random_state=42`). Zero missing values.
- **Features:** `16` continuous morphological measurements (dimension, shape, and shape factors).
- **Classes (7):** `BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`.

---

## Main Model Comparison (5×5 Nested Stratified CV — `X_train` Only)

All models were evaluated on the **exact same 5 outer folds** of `X_train` (`n = 10,834`), with hyperparameter tuning strictly inside each fold's 5-fold inner CV (`scoring="f1_macro"`). `X_test` was never read during model selection.

| Model | Macro F1 (Mean ± Std) | Weighted F1 (Mean ± Std) | Accuracy (Mean ± Std) | Balanced Accuracy | Mean Fit Time (s) | Single-Sample Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **0.9423 ± 0.0051** | **0.9312 ± 0.0046** | **0.9312 ± 0.0047** | **0.9406 ± 0.0053** | 0.796 | 2.81 |
| MLP Classifier | 0.9392 ± 0.0055 | 0.9277 ± 0.0054 | 0.9275 ± 0.0055 | 0.9376 ± 0.0059 | 2.192 | 2.34 |
| KNN | 0.9365 ± 0.0053 | 0.9239 ± 0.0055 | 0.9239 ± 0.0057 | 0.9348 ± 0.0056 | 0.013 | 2.99 |
| Random Forest | 0.9364 ± 0.0063 | 0.9253 ± 0.0059 | 0.9253 ± 0.0060 | 0.9346 ± 0.0064 | 11.795 | 41.14 |
| Decision Tree | 0.9232 ± 0.0075 | 0.9117 ± 0.0098 | 0.9115 ± 0.0101 | 0.9216 ± 0.0077 | 0.212 | 1.58 |
| GaussianNB (Scaled) | 0.9066 ± 0.0071 | 0.8971 ± 0.0067 | 0.8970 ± 0.0069 | 0.9077 ± 0.0061 | 0.018 | 2.23 |
| Dummy (Stratified) | 0.1515 ± 0.0057 | 0.1804 ± 0.0036 | 0.1809 ± 0.0035 | 0.1515 ± 0.0054 | 0.001 | 1.07 |
| Dummy (Most Frequent) | 0.0593 ± 0.0001 | 0.1087 ± 0.0002 | 0.2619 ± 0.0003 | 0.1429 ± 0.0000 | 0.001 | 0.26 |

> **Key fix (GaussianNB):** Adding `StandardScaler` inside the `GaussianNB` pipeline resolved the variance-smoothing scale distortion caused by large raw feature magnitudes (`Area` vs. `ShapeFactor2`), bringing Macro F1 to **0.9066 ± 0.0071**.

<p align="center">
  <img src="reports/figures/nested_cv_5x5/model_comparison_macro_f1.png" alt="5x5 Nested CV Model Comparison" width="700">
</p>

---

## Final Locked Model Performance (`X_test`, One-Shot Evaluation)

None of the four Dermason–Sıra interventions delivered statistically significant improvement over the baseline, so they were **excluded**. Before opening `X_test`, a `StandardScaler + SVC(kernel="rbf", C=10.0, gamma="scale")` pipeline was locked via 5-fold Stratified CV on `X_train` and SHA-256 recorded in `models/final_svm_lock.json`.

| Metric | Value | Operational Property | Value |
| :--- | :---: | :--- | :---: |
| **Macro F1** | **0.9347** | Training Time (`n = 10,834`) | `1.1129 s` |
| **Weighted F1** | **0.9236** | Batch Predict Time (`n = 2,709`) | `0.7897 s` |
| **Accuracy** | **0.9236** | Single-Sample Latency | `3.1215 ms` |
| **Balanced Accuracy** | **0.9340** | Model File Size | `429.95 KB` (`440,269 B`) |
| **Total Test Errors** | `207 / 2,709` | Peak RSS (evaluation script) | `1,660.45 MiB` |
| **DERMASON ↔ SIRA Errors** | `94` (`43 D→S`, `51 S→D`; **45.41%**) | Model SHA-256 (prefix) | `8e78319d5b3e4db6...` |

**Per-Class Test F1:** `BOMBAY` **1.0000** · `HOROZ` **0.9536** · `SEKER` **0.9485** · `CALI` **0.9315** · `DERMASON` **0.9193** · `BARBUNYA` **0.9184** · `SIRA` **0.8718**.

<p align="center">
  <img src="reports/figures/final_model/final_svm_test_confusion_matrix.png" alt="Final SVM RBF Test Confusion Matrix" width="600">
</p>

> **Scientific transparency:** `X_test` had previously been used in the legacy pre-audit notebook version. In the audited protocol it was completely isolated from model selection and tuning, but these test metrics should still be interpreted alongside the **5×5 Nested CV** results as the primary unbiased evidence. See [`docs/FINAL_EVALUATION_REPORT.md`](docs/FINAL_EVALUATION_REPORT.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## Dermason–Sıra Error Analysis (Negative Results & Selective Prediction)

Because collinearity distorts standard single-feature permutation importance, we first ran **Grouped Permutation Importance** (`Spearman |ρ| ≥ 0.90`, `X_train` CV only). The 7-feature size cluster (`Area, Perimeter, MajorAxisLength, MinorAxisLength, ConvexArea, EquivDiameter, ShapeFactor1`) dominated with **0.3574 ± 0.0043** Macro F1 drop, followed by `roundness` (**0.0497 ± 0.0043**).

We then re-implemented and evaluated four interventions across **5 seeds (`42, 52, 62, 72, 82`) × 5 outer folds** (25 paired evaluations; Nadeau–Bengio corrected *t*-test + Holm–Bonferroni adjustment):

| Method (vs. Baseline SVC RBF) | Binary Δ Macro F1 | Binary `p_Holm` | 7-Class Δ Macro F1 | 7-Class `p_Holm` |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`SVC RBF`) | `0.0000` (`0.9277`) | — | `0.0000` (`0.9435`) | — |
| Feature Engineering | `-0.0013` | `0.8230` | `+0.0002` | `1.0000` |
| Boundary Cleaning (Hard Removal) | `-0.0011` | `0.8230` | `-0.0000` | `1.0000` |
| Ambiguous Suppression (Soft Downweight) | `-0.0016` | `0.8230` | `-0.0007` | `1.0000` |
| Threshold Tuning (Nested CV) | `-0.0018` | `0.8230` | `-0.0000` | `1.0000` |

**Result:** No intervention achieved statistically or practically significant improvement (`p_Holm ≥ 0.8230`). The Dermason–Sıra overlap reflects genuine morphological similarity rather than a simple decision-threshold or noise-cleaning defect.

**Selective Prediction (Abstention):** Using SVC decision-margin thresholds trades coverage for lower error risk—this is *not* equivalent to standard full-coverage accuracy:
- **7-class (`τ = 1.0`):** `94.63%` coverage (`~116.4` abstained per fold) reduces selective risk from `6.75%` to `5.25%` (covered accuracy `94.75%`).
- **Binary Dermason–Sıra (`τ = 1.0`):** `82.15%` coverage reduces selective risk from `7.03%` to `2.16%` (covered accuracy `97.84%`).

<p align="center">
  <img src="reports/figures/dermason_sira_study/binary_methods_delta.png" alt="Binary Dermason-Sira Intervention Deltas" width="520">
  <img src="reports/figures/dermason_sira_study/binary_selective_risk.png" alt="Binary Dermason-Sira Coverage vs Selective Risk" width="520">
</p>

Full details: [`docs/DERMASON_SIRA_STUDY_DESIGN.md`](docs/DERMASON_SIRA_STUDY_DESIGN.md) · [`docs/DERMASON_SIRA_RESULTS_REPORT.md`](docs/DERMASON_SIRA_RESULTS_REPORT.md).

---

## Installation & Usage

> **Python compatibility:** `requires-python = ">=3.11"` (verified against pinned `numpy==2.4.4`, `pandas==3.0.2`, `scikit-learn==1.8.0`, and `scipy==1.17.1` metadata). Verified in GitHub Actions CI across **Python 3.11, 3.12, 3.13, and 3.14**; Python 3.10 is **not** compatible with these pinned versions.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install package with development & QA tools
python -m pip install -e ".[dev]"

# 3. Reproduce canonical CSV splits from raw Excel (optional)
dry-bean-prepare-data

# 4. Run batch prediction with the locked final model
dry-bean-predict --input-csv data/sample_beans_input.csv --output-csv predictions.csv

# 5. Run single-sample prediction (comma-separated 16 features)
dry-bean-predict --single-features "28395,610.291,208.178117,173.888747,1.197191,0.549812,28715,190.141097,0.763923,0.988856,0.958027,0.913358,0.007332,0.003147,0.834222,0.998724"

# 6. Static analysis and automated tests (with line & branch coverage)
ruff check src tests
pytest --cov=src/dry_bean --cov-branch --cov-report=term-missing --cov-fail-under=85 tests/
```

> **Security notice:** `models/final_svm_rbf.joblib` uses Python `pickle`/`joblib` serialization. Only load `.joblib` model artifacts from trusted, SHA-256-verified sources—untrusted pickle files can execute arbitrary code.

---

## Project Architecture

```text
dry-bean-veri-bilimi-projesi-main/
├── .github/workflows/ci.yml      # GitHub Actions CI (Ruff, pytest, coverage, CLI, pip-audit)
├── data/                         # Raw Excel, deduplicated CSV splits, sample CLI input, DATA_LICENSE.md
├── docs/                         # Methodology, Model Card, study reports, references, LEARNING_GUIDE_TR.md
├── models/                       # Locked final SVM artifact, lock metadata, and SHA-256 metadata
├── notebooks/                    # Original & audited notebooks (00–04)
├── reports/
│   ├── figures/                  # Publication-ready PNG plots (nested_cv_5x5, dermason_sira_study, final_model)
│   └── results/                  # Reproducible CSV/JSON outputs and experiment metadata
├── src/dry_bean/
│   ├── config.py                 # Centralized seeds, labels, pipelines, and search grids
│   ├── paths.py                  # Repo root resolution, SHA-256, and RSS memory helpers
│   ├── data_prep.py              # Deterministic data cleaning, splitting, and scaling CLI
│   ├── evaluation.py             # Shared 5x5 Nested CV & metric computation engine
│   ├── grouped_importance.py     # Correlation-clustered permutation importance (train-only)
│   ├── dermason_sira.py          # Re-implemented interventions, stats tests & selective risk
│   ├── cli.py                    # Validated inference CLI (dry-bean-predict)
│   ├── run_nested_cv.py          # Runner for 5x5 Nested CV benchmark
│   ├── run_dermason_sira_study.py# Runner for 5-seed Dermason-Sıra study
│   └── run_final_evaluation.py   # Runner for locked final model training & test evaluation
├── tests/                        # 31 automated tests (96.99% line / 86.73% branch / 95.48% combined)
├── AUTHORS.md                    # Co-ownership and contribution structure
├── THIRD_PARTY_NOTICES.md        # Dataset and dependency license separation
├── pyproject.toml                # Packaging, CLI entry points, Ruff & pytest config
├── requirements.txt              # Pinned runtime dependencies
└── requirements-dev.txt          # Development, QA & notebook dependencies
```

---

## Limitations, Licenses & Credits

- **Historical test exposure:** `X_test` was evaluated in an earlier pre-audit notebook version; interpret final test numbers together with Nested CV.
- **No external dataset validation:** Performance reflects a single studio-imaging dry bean dataset; generalization to field lighting or other cultivars is untested.
- **Dataset & references:** UCI Dry Bean Dataset is **CC BY 4.0** ([`data/DATA_LICENSE.md`](data/DATA_LICENSE.md)). Copyrighted third-party PDFs are **not** redistributed; citations & DOIs live in [`docs/REFERENCES.md`](docs/REFERENCES.md) and [`docs/references.bib`](docs/references.bib).
- **Third-party packages:** All runtime dependencies use permissive licenses (BSD-3-Clause, MIT, Matplotlib); see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Co-authors & code license:** Original source code, notebooks, tests, and documentation are jointly owned by **Ahmet Çolak** and **Gürhan Boğaz** ([`AUTHORS.md`](AUTHORS.md)) and licensed under the **MIT License** ([`LICENSE`](LICENSE)). Third-party data (`CC BY 4.0`) and dependencies remain under their own licenses.
- **Learning guide (TR):** A comprehensive Turkish walkthrough of every algorithm, statistical test, fix, and engineering choice is available in [`docs/LEARNING_GUIDE_TR.md`](docs/LEARNING_GUIDE_TR.md).
