"""CLI, girdi doğrulama, model yükleme ve otomatik veri hazırlama testleri."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dry_bean.cli import (  # noqa: E402
    load_trusted_model,
    predict_dataframe,
    validate_feature_dataframe,
)
from dry_bean.cli import main as cli_main  # noqa: E402
from dry_bean.config import CLASS_LABELS  # noqa: E402
from dry_bean.data_prep import (  # noqa: E402
    REQUIRED_FEATURE_COLUMNS,
    prepare_dry_bean_data,
)
from dry_bean.data_prep import main as data_prep_main  # noqa: E402
from dry_bean.paths import get_project_root  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = PROJECT_ROOT / "models" / "final_svm_rbf.joblib"
SAMPLE_CSV = DATA_DIR / "sample_beans_input.csv"


def test_get_project_root_resolves_repo() -> None:
    root = get_project_root()
    assert (root / "pyproject.toml").exists()
    assert (root / "data" / "Dry_Bean_Dataset.xlsx").exists()


def test_validate_feature_dataframe_rejects_invalid_inputs() -> None:
    sample = pd.read_csv(SAMPLE_CSV)
    valid = validate_feature_dataframe(sample)
    assert list(valid.columns) == list(REQUIRED_FEATURE_COLUMNS)

    # Boş DataFrame
    with pytest.raises(ValueError, match="boş"):
        validate_feature_dataframe(sample.iloc[0:0])

    # Eksik sütun
    with pytest.raises(ValueError, match="Eksik"):
        validate_feature_dataframe(sample.drop(columns=["Area"]))

    # Ekstra sütun
    extra = sample.copy()
    extra["Class"] = "SEKER"
    with pytest.raises(ValueError, match="ekstra"):
        validate_feature_dataframe(extra)

    # Eksik (NaN) değer
    with_nan = sample.copy()
    with_nan.loc[0, "roundness"] = np.nan
    with pytest.raises(ValueError, match="eksik veya sayısal olmayan"):
        validate_feature_dataframe(with_nan)

    # Sayısal olmayan metin
    with_str = sample.copy()
    with_str["Area"] = with_str["Area"].astype(object)
    with_str.loc[0, "Area"] = "not_a_number"
    with pytest.raises(ValueError, match="eksik veya sayısal olmayan"):
        validate_feature_dataframe(with_str)

    # Inf değer
    with_inf = sample.copy()
    with_inf.loc[0, "Perimeter"] = np.inf
    with pytest.raises(ValueError, match="sonsuz"):
        validate_feature_dataframe(with_inf)

    # Negatif fiziksel alan
    with_neg = sample.copy()
    with_neg.loc[0, "Area"] = -10.0
    with pytest.raises(ValueError, match="kesin pozitif"):
        validate_feature_dataframe(with_neg)

    # [0, 1] dışı oran
    with_oob = sample.copy()
    with_oob.loc[0, "roundness"] = 1.5
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_feature_dataframe(with_oob)


def test_load_trusted_model_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_trusted_model(tmp_path / "missing.joblib")

    bad_ext = tmp_path / "model.pkl"
    bad_ext.write_bytes(b"dummy")
    with pytest.raises(ValueError, match=".joblib"):
        load_trusted_model(bad_ext)


def test_cli_batch_and_single_prediction_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Toplu CSV tahmini
    out_csv = tmp_path / "preds.csv"
    rc = cli_main(["--model-path", str(MODEL_PATH), "--input-csv", str(SAMPLE_CSV), "--output-csv", str(out_csv)])
    assert rc == 0
    assert out_csv.exists()
    pred_df = pd.read_csv(out_csv)
    assert len(pred_df) == 5
    assert set(pred_df["predicted_class"]).issubset(set(CLASS_LABELS))
    assert "decision_margin" in pred_df.columns

    # 2. Tek örnek JSON tahmini
    row_dict = pd.read_csv(SAMPLE_CSV).iloc[0].to_dict()
    rc2 = cli_main(["--model-path", str(MODEL_PATH), "--single-json", json.dumps(row_dict)])
    assert rc2 == 0
    captured = capsys.readouterr().out.strip().splitlines()[-1]
    payload = json.loads(captured)
    assert payload["predicted_class"] in CLASS_LABELS
    assert isinstance(payload["decision_margin"], float)

    # 3. Tek örnek virgülle ayrılmış özellikler
    vals = ",".join(str(row_dict[c]) for c in REQUIRED_FEATURE_COLUMNS)
    rc3 = cli_main(["--model-path", str(MODEL_PATH), "--single-features", vals])
    assert rc3 == 0

    # 4. Geçersiz girdi hata kodu (1)
    rc_bad = cli_main(["--model-path", str(MODEL_PATH), "--single-features", "1,2,3"])
    assert rc_bad == 1


def test_predict_dataframe_directly() -> None:
    model = load_trusted_model(MODEL_PATH)
    sample = pd.read_csv(SAMPLE_CSV)
    res = predict_dataframe(model, sample)
    assert len(res) == 5
    assert set(res["predicted_class"]).issubset(set(CLASS_LABELS))


def test_prepare_dry_bean_data_reproduces_canonical_splits(tmp_path: Path) -> None:
    summary = prepare_dry_bean_data(
        raw_excel_path=DATA_DIR / "Dry_Bean_Dataset.xlsx",
        output_dir=tmp_path,
        random_state=42,
    )
    assert summary["n_raw"] == 13611
    assert summary["n_duplicates_removed"] == 68
    assert summary["n_clean"] == 13543
    assert summary["n_train"] == 10834
    assert summary["n_test"] == 2709

    # Kanonik data/ dosyalarıyla sayısal ve etiket özdeşliği doğrulaması
    for fname in ("X_train.csv", "X_test.csv", "X_train_scaled.csv", "X_test_scaled.csv"):
        orig_df = pd.read_csv(DATA_DIR / fname)
        new_df = pd.read_csv(tmp_path / fname)
        assert list(orig_df.columns) == list(new_df.columns)
        assert np.allclose(orig_df.to_numpy(), new_df.to_numpy(), atol=1e-12)

    for fname in ("y_train.csv", "y_test.csv"):
        orig_y = pd.read_csv(DATA_DIR / fname).squeeze()
        new_y = pd.read_csv(tmp_path / fname).squeeze()
        assert orig_y.equals(new_y)

    # CLI sarmalayıcı başarı ve hata senaryoları
    out_cli = tmp_path / "cli_out"
    assert data_prep_main(["--raw-path", str(DATA_DIR / "Dry_Bean_Dataset.xlsx"), "--output-dir", str(out_cli)]) == 0
    assert (out_cli / "X_train_scaled.csv").exists()

    with pytest.raises(FileNotFoundError):
        data_prep_main(["--raw-path", str(tmp_path / "missing.xlsx"), "--output-dir", str(tmp_path)])


def test_prepare_dry_bean_data_rejects_bad_schema_and_nans(tmp_path: Path) -> None:
    bad_cols = tmp_path / "bad_cols.xlsx"
    pd.DataFrame({"Area": [1.0, 2.0]}).to_excel(bad_cols, index=False)
    with pytest.raises(ValueError, match="eksik sütunlar"):
        prepare_dry_bean_data(bad_cols, tmp_path / "out1")

    with_nan = tmp_path / "with_nan.xlsx"
    sample = pd.read_csv(SAMPLE_CSV).copy()
    sample["Class"] = "SEKER"
    sample.loc[0, "Area"] = np.nan
    sample.to_excel(with_nan, index=False)
    with pytest.raises(ValueError, match="eksik değer"):
        prepare_dry_bean_data(with_nan, tmp_path / "out2")


def test_cli_additional_error_and_stdout_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # DataFrame olmayan girdi reddedilmeli
    with pytest.raises(ValueError, match="DataFrame"):
        validate_feature_dataframe([1, 2, 3])  # type: ignore[arg-type]

    # Eksik girdi CSV dosyası
    assert cli_main(["--model-path", str(MODEL_PATH), "--input-csv", str(tmp_path / "none.csv")]) == 1

    # Bozuk JSON söz dizimi ve nesne olmayan JSON
    assert cli_main(["--model-path", str(MODEL_PATH), "--single-json", "{invalid-json"]) == 1
    assert cli_main(["--model-path", str(MODEL_PATH), "--single-json", "[1, 2, 3]"]) == 1

    # --output-csv olmadan stdout tablo çıktısı
    rc = cli_main(["--model-path", str(MODEL_PATH), "--input-csv", str(SAMPLE_CSV)])
    assert rc == 0
    assert "predicted_class" in capsys.readouterr().out

    # decision_function içermeyen modelle predict_dataframe çalışabilmeli
    class _PredictOnlyModel:
        def predict(self, df: pd.DataFrame) -> np.ndarray:
            return np.full(len(df), "SEKER")

    out = predict_dataframe(_PredictOnlyModel(), pd.read_csv(SAMPLE_CSV))
    assert "predicted_class" in out.columns
    assert "decision_margin" not in out.columns
