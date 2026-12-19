"""Nihai SVM (RBF) kilit dosyası, kaydedilmiş model ve tek seferlik test değerlendirmesi testleri."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FINAL_RES_DIR = PROJECT_ROOT / "reports" / "results" / "final_evaluation"
FINAL_FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "final_model"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_final_lock_and_metadata_integrity() -> None:
    lock = json.loads((MODELS_DIR / "final_svm_lock.json").read_text(encoding="utf-8"))
    meta = json.loads((MODELS_DIR / "final_svm_metadata.json").read_text(encoding="utf-8"))

    assert lock["locked_before_test_evaluation"] is True
    assert lock["selected_params"] == meta["selected_params"]
    assert "X_test.csv" in lock["data_sha256"]

    # Veri dosyalarının SHA-256 değerlerinin kilit kaydıyla birebir eşleştiğini doğrula
    for fname, expected_hash in lock["data_sha256"].items():
        assert _sha256(DATA_DIR / fname) == expected_hash, f"SHA-256 uyuşmazlığı: {fname}"

    # Model dosyasının SHA-256 doğrulaması
    model_path = MODELS_DIR / "final_svm_rbf.joblib"
    assert model_path.exists()
    assert _sha256(model_path) == meta["model_sha256"]


def test_saved_final_model_reproduces_recorded_test_metrics() -> None:
    model = joblib.load(MODELS_DIR / "final_svm_rbf.joblib")
    recorded = json.loads((FINAL_RES_DIR / "final_test_metrics.json").read_text(encoding="utf-8"))

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test) == 2709
    assert np.isclose(f1_score(y_test, y_pred, average="macro"), recorded["macro_f1"], atol=1e-12)
    assert np.isclose(accuracy_score(y_test, y_pred), recorded["accuracy"], atol=1e-12)
    assert (FINAL_FIG_DIR / "final_svm_test_confusion_matrix.png").exists()
    assert (FINAL_RES_DIR / "final_test_per_class.csv").exists()
    assert (FINAL_RES_DIR / "final_test_confusion_matrix.csv").exists()


def test_previous_experiment_artifacts_untouched() -> None:
    nested_meta = json.loads(
        (PROJECT_ROOT / "reports" / "results" / "nested_cv_5x5" / "experiment_metadata.json").read_text(encoding="utf-8")
    )
    ds_meta = json.loads(
        (PROJECT_ROOT / "reports" / "results" / "dermason_sira_study" / "study_metadata.json").read_text(encoding="utf-8")
    )
    assert nested_meta["protocol"]["held_out_test_used"] is False
    assert ds_meta["held_out_test_used"] is False
