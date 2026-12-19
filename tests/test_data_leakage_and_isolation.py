"""Veri bölünmesi, ön işleme izolasyonu ve veri sızıntısı (B-04) doğrulama testleri."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
NB04_PATH = PROJECT_ROOT / "notebooks" / "04_ozellik_muhendisligi_ve_dermason_sira_analizi.ipynb"
NB03_PATH = PROJECT_ROOT / "notebooks" / "03_sonuclari_birlestirme.ipynb"


def _load_nb_code_cells(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return ["".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "code"]


def test_raw_and_clean_deduplication() -> None:
    raw = pd.read_excel(DATA_DIR / "Dry_Bean_Dataset.xlsx")
    clean = pd.read_csv(DATA_DIR / "dry_bean_clean.csv")

    assert raw.shape == (13611, 17)
    assert raw.isna().sum().sum() == 0
    assert raw.duplicated().sum() == 68
    assert set(raw[raw.duplicated(keep="first")]["Class"].unique()) == {"HOROZ"}

    assert clean.shape == (13543, 17)
    assert clean.duplicated().sum() == 0
    feat_cols = [c for c in clean.columns if c != "Class"]
    assert clean.duplicated(subset=feat_cols).sum() == 0


def test_train_test_disjoint_and_stratified() -> None:
    clean = pd.read_csv(DATA_DIR / "dry_bean_clean.csv")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    assert X_train.shape == (10834, 16)
    assert X_test.shape == (2709, 16)
    assert len(y_train) == 10834
    assert len(y_test) == 2709

    train_rows = set(map(tuple, X_train.to_numpy()))
    test_rows = set(map(tuple, X_test.to_numpy()))
    assert len(train_rows & test_rows) == 0, "Eğitim ve test kümeleri kesişmemelidir."

    full_props = clean["Class"].value_counts(normalize=True).sort_index()
    train_props = y_train.value_counts(normalize=True).sort_index()
    test_props = y_test.value_counts(normalize=True).sort_index()
    assert np.allclose(full_props.values, train_props.values, atol=1e-3)
    assert np.allclose(full_props.values, test_props.values, atol=1e-3)


def test_standard_scaler_fit_strictly_on_train() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    X_train_scaled = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
    X_test_scaled = pd.read_csv(DATA_DIR / "X_test_scaled.csv")

    scaler = StandardScaler().fit(X_train)
    assert np.allclose(X_train_scaled.to_numpy(), scaler.transform(X_train), atol=1e-12)
    assert np.allclose(X_test_scaled.to_numpy(), scaler.transform(X_test), atol=1e-12)

    # Full-dataset scaler ile uyuşmadığını (yani test istatistiklerinin sızmadığını) doğrula
    full_scaler = StandardScaler().fit(pd.concat([X_train, X_test], ignore_index=True))
    assert not np.allclose(scaler.mean_, full_scaler.mean_, atol=1e-6)


def test_cv_fold_isolation_on_dermason_sira_train_only() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

    mask = y_train.isin(["DERMASON", "SIRA"])
    X_ds_dev = X_train.loc[mask].reset_index(drop=True)
    y_ds_dev = (y_train.loc[mask] == "SIRA").astype(int).reset_index(drop=True)

    assert len(X_ds_dev) == 4946  # 2837 DERMASON + 2109 SIRA (yalnızca X_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    full_dev_mean = X_ds_dev.mean().to_numpy()
    seen_val_indices: set[int] = set()

    for tr_idx, va_idx in cv.split(X_ds_dev, y_ds_dev):
        assert len(set(tr_idx) & set(va_idx)) == 0
        seen_val_indices.update(va_idx.tolist())

        pipe = Pipeline([("scaler", StandardScaler())])
        pipe.fit(X_ds_dev.iloc[tr_idx])
        fold_scaler: StandardScaler = pipe.named_steps["scaler"]

        expected_mean = X_ds_dev.iloc[tr_idx].mean().to_numpy()
        expected_scale = X_ds_dev.iloc[tr_idx].std(ddof=0).to_numpy()
        assert np.allclose(fold_scaler.mean_, expected_mean, atol=1e-12)
        assert np.allclose(fold_scaler.scale_, expected_scale, atol=1e-12)
        assert not np.allclose(fold_scaler.mean_, full_dev_mean, atol=1e-6)

    assert len(seen_val_indices) == len(X_ds_dev)


def test_nb04_static_leakage_free_and_valid_syntax() -> None:
    nb = json.loads(NB04_PATH.read_text(encoding="utf-8"))
    code_cells = _load_nb_code_cells(NB04_PATH)
    joined_code = "\n\n".join(code_cells)

    # Tüm kod hücreleri geçerli Python sözdizimine sahip olmalıdır
    for idx, src in enumerate(code_cells):
        ast.parse(src, filename=f"nb04_code_cell_{idx}")

    # Kilitli test seti veya tam temiz veri dosyası NB04 kodunda yüklenmemelidir
    for forbidden in ("dry_bean_clean.csv", "Dry_Bean_Dataset.xlsx", "X_test.csv", "y_test.csv", "X_test_scaled.csv"):
        assert forbidden not in joined_code, f"NB04 kodunda yasaklı veri referansı bulundu: {forbidden}"

    # Yalnızca X_train.csv ve y_train.csv yüklenmelidir
    assert "X_train.csv" in joined_code
    assert "y_train.csv" in joined_code

    # CV öncesi bağımsız fit_transform sızıntısı olmamalıdır
    assert ".fit_transform(" not in joined_code
    assert "Pipeline([" in joined_code

    # Ayrı CV tohumları açıkça tanımlanmalıdır
    assert "RANDOM_STATE = 42" in joined_code
    assert "MODEL_FAMILY_CV_SEED = 42" in joined_code
    assert "THRESHOLD_OUTER_CV_SEED = 142" in joined_code

    # Eski sızıntılı çıktılar temizlenmiş olmalıdır
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == []
            assert cell.get("execution_count") is None


def test_nb03_has_test_set_selection_guard() -> None:
    nb = json.loads(NB03_PATH.read_text(encoding="utf-8"))
    cell12_md = "".join(nb["cells"][12].get("source", ""))
    cell13_code = "".join(nb["cells"][13].get("source", ""))
    assert "MODEL SEÇİMİ DEĞİLDİR" in cell12_md
    assert "model seçimi için kullanılmamalıdır" in cell13_code


def test_legacy_invalidated_outputs_are_separated() -> None:
    """Geçersiz kılınmış eski NB04 sonuçları ve kodu olmayan final_*.png görselleri depoda olmamalıdır."""
    assert not (PROJECT_ROOT / "reports" / "results" / "dermason_sira_permutation_importance.csv").exists()
    assert not (PROJECT_ROOT / "reports" / "results" / "dermason_sira_threshold_tuning_repeated_cv.csv").exists()
    assert not (PROJECT_ROOT / "reports" / "results" / "dermason_sira_threshold_tuning_summary.csv").exists()
    assert not (PROJECT_ROOT / "reports" / "figures" / "final_fe_comparison.png").exists()
    assert not (PROJECT_ROOT / "reports" / "figures" / "final_boundary_methods_comparison.png").exists()
    assert not (PROJECT_ROOT / "readable_data").exists()
