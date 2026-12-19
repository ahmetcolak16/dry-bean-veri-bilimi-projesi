"""Deney çalıştırıcı betikleri (run_*.py) ve ortak yardımcı fonksiyon testleri.

Tüm çalıştırıcı testleri geçici klasörlerde (tmp_path) ve sentetik küçük veri
kümeleriyle izole olarak çalıştırılır; gerçek reports/, models/ ve data/
çıktılarına hiçbir şekilde yazılmaz veya mevcut sonuçların üzerine yazılmaz.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dry_bean import run_dermason_sira_study, run_final_evaluation, run_nested_cv  # noqa: E402
from dry_bean.config import CLASS_LABELS  # noqa: E402
from dry_bean.data_prep import REQUIRED_FEATURE_COLUMNS  # noqa: E402
from dry_bean.paths import current_tree_rss_mb, get_project_root, sha256_file  # noqa: E402


def _make_synthetic_dataset(
    n_per_class: int = 12,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """7 sınıflı küçük, tekrarlanabilir ve ayrılabilir sentetik Dry Bean verisi üretir."""
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []
    labels: list[str] = []
    for idx, cls in enumerate(CLASS_LABELS):
        center = np.full(len(REQUIRED_FEATURE_COLUMNS), fill_value=(idx + 1) * 1.5)
        block = rng.normal(loc=center, scale=0.3, size=(n_per_class, len(REQUIRED_FEATURE_COLUMNS)))
        rows.append(block)
        labels.extend([cls] * n_per_class)
    X = pd.DataFrame(np.vstack(rows), columns=list(REQUIRED_FEATURE_COLUMNS))
    y = pd.Series(labels, name="Class")
    return X, y


def _write_synthetic_data_dir(base: Path, n_train_per_cls: int = 10, n_test_per_cls: int = 4) -> None:
    data_dir = base / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr = _make_synthetic_dataset(n_per_class=n_train_per_cls, seed=11)
    X_te, y_te = _make_synthetic_dataset(n_per_class=n_test_per_cls, seed=29)
    X_tr.to_csv(data_dir / "X_train.csv", index=False)
    y_tr.to_csv(data_dir / "y_train.csv", index=False)
    X_te.to_csv(data_dir / "X_test.csv", index=False)
    y_te.to_csv(data_dir / "y_test.csv", index=False)
    # run_final_evaluation SHA-256 için bu dosyaları okur
    pd.concat([X_tr, y_tr], axis=1).to_csv(data_dir / "dry_bean_clean.csv", index=False)
    (data_dir / "Dry_Bean_Dataset.xlsx").write_bytes(b"synthetic-raw-placeholder")


def test_paths_helpers_sha256_root_and_rss(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. sha256_file bilinen özetle eşleşmeli
    sample = tmp_path / "payload.bin"
    raw = b"dry-bean-integrity-check"
    sample.write_bytes(raw)
    assert sha256_file(sample) == hashlib.sha256(raw).hexdigest()

    # 2. get_project_root marker yoksa fallback yolunu döndürmeli
    isolated = tmp_path / "a" / "b" / "c"
    isolated.mkdir(parents=True)
    fallback = get_project_root(start=isolated)
    assert fallback == Path(run_nested_cv.__file__).resolve().parents[2]

    # 3. current_tree_rss_mb pozitif MiB döndürmeli ve kaybolan alt süreç hatasını yutmalı
    rss = current_tree_rss_mb()
    assert rss > 0.0

    class _GoneChild:
        def memory_info(self) -> Any:
            raise psutil.NoSuchProcess(pid=999999)

    class _FakeProc:
        def memory_info(self) -> Any:
            return type("Mem", (), {"rss": 1024 * 1024})()

        def children(self, recursive: bool = True) -> list[Any]:
            return [_GoneChild()]

    monkeypatch.setattr(psutil, "Process", lambda: _FakeProc())
    assert current_tree_rss_mb() == pytest.approx(1.0)


def test_run_nested_cv_isolated_with_synthetic_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_synthetic_data_dir(tmp_path, n_train_per_cls=6, n_test_per_cls=2)

    meta_env = run_nested_cv._collect_environment_metadata()
    assert "python_version" in meta_env
    assert "package_versions" in meta_env
    assert "scikit-learn" in meta_env["package_versions"]

    # Minimal sahte benchmark çıktısı (tüm şema alanlarını içerir)
    def _fake_nested_benchmark(**kwargs: Any) -> dict[str, Any]:
        summary_df = pd.DataFrame(
            [
                {"model": "Dummy (most_frequent)", "macro_f1_mean": 0.1, "macro_f1_std": 0.0},
                {"model": "SVM", "macro_f1_mean": 0.92, "macro_f1_std": 0.01},
            ]
        )
        per_class_rows = [
            {"model": m, "class": c, "f1_mean": 0.9 if m == "SVM" else 0.1}
            for m in ("Dummy (most_frequent)", "SVM")
            for c in CLASS_LABELS
        ]
        nested_sel_df = pd.DataFrame(
            [
                {
                    "outer_fold": i,
                    "selected_model": "SVM",
                    "macro_f1": 0.92,
                    "weighted_f1": 0.92,
                    "accuracy": 0.92,
                    "balanced_accuracy": 0.92,
                }
                for i in range(1, 3)
            ]
        )
        return {
            "fold_results": pd.DataFrame([{"model": "SVM", "outer_fold": 1, "macro_f1": 0.92}]),
            "summary": summary_df,
            "selected_hyperparameters": pd.DataFrame([{"model": "SVM", "outer_fold": 1, "best_params": "{}"}]),
            "per_class_summary": pd.DataFrame(per_class_rows),
            "oof_predictions": pd.DataFrame([{"index": 0, "y_true": "SEKER", "y_pred": "SEKER"}]),
            "nested_model_selection": nested_sel_df,
            "peak_rss_mb": 123.4,
            "warnings_log": [],
            "failures_log": [],
        }

    def _fake_gpi(**kwargs: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        folds = pd.DataFrame([{"fold": 1, "group": "G01", "importance": 0.25}])
        summary = pd.DataFrame(
            [
                {
                    "group": "G01",
                    "members": "Area + Perimeter + MajorAxisLength + MinorAxisLength + ConvexArea",
                    "n_features": 5,
                    "mean_importance": 0.25,
                    "std_across_folds": 0.02,
                },
                {
                    "group": "G02",
                    "members": "roundness",
                    "n_features": 1,
                    "mean_importance": 0.05,
                    "std_across_folds": 0.01,
                },
            ]
        )
        return folds, summary

    monkeypatch.setattr(run_nested_cv, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(run_nested_cv, "run_nested_cv_benchmark", _fake_nested_benchmark)
    monkeypatch.setattr(run_nested_cv, "compute_grouped_permutation_importance_cv", _fake_gpi)

    run_nested_cv.main()

    res_dir = tmp_path / "reports" / "results" / "nested_cv_5x5"
    fig_dir = tmp_path / "reports" / "figures" / "nested_cv_5x5"
    assert (res_dir / "model_summary.csv").exists()
    assert (res_dir / "fold_results.csv").exists()
    assert (res_dir / "dermason_sira_grouped_permutation_importance_summary.csv").exists()
    assert (fig_dir / "model_comparison_macro_f1.png").exists()
    assert (fig_dir / "per_class_f1_heatmap.png").exists()
    assert (fig_dir / "dermason_sira_grouped_permutation_importance.png").exists()

    meta = json.loads((res_dir / "experiment_metadata.json").read_text(encoding="utf-8"))
    assert meta["protocol"]["held_out_test_used"] is False
    assert meta["failures_count"] == 0


def test_run_dermason_sira_study_isolated_with_synthetic_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_synthetic_data_dir(tmp_path, n_train_per_cls=8, n_test_per_cls=2)

    # Boş selective_prediction DataFrame erken dönüş dalını kontrol et
    empty_sel_out = tmp_path / "empty_sel.png"
    run_dermason_sira_study._plot_selective_risk(pd.DataFrame(), "Boş", empty_sel_out)
    assert not empty_sel_out.exists()

    def _fake_multiseed(
        X: pd.DataFrame,
        y: pd.Series,
        task_mode: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        labels_n = 2 if task_mode == "binary" else len(CLASS_LABELS)
        summary = pd.DataFrame(
            [
                {"method": "Baseline (SVC RBF)", "delta_macro_f1_mean": 0.0, "delta_macro_f1_std": 0.0},
                {"method": "Feature Engineering", "delta_macro_f1_mean": 0.002, "delta_macro_f1_std": 0.001},
            ]
        )
        seed_means = pd.DataFrame(
            [
                {"method": "Baseline (SVC RBF)", "seed": 42, "delta_macro_f1_vs_baseline": 0.0},
                {"method": "Feature Engineering", "seed": 42, "delta_macro_f1_vs_baseline": 0.002},
                {"method": "Feature Engineering", "seed": 52, "delta_macro_f1_vs_baseline": -0.001},
            ]
        )
        sel_df = pd.DataFrame(
            [
                {"margin_threshold": 0.0, "coverage_mean": 1.0, "selective_risk_mean": 0.05},
                {"margin_threshold": 0.5, "coverage_mean": 0.9, "selective_risk_mean": 0.02},
            ]
        )
        cm = np.eye(labels_n, dtype=int) * 5
        return {
            "fold_results": pd.DataFrame([{"method": "Baseline (SVC RBF)", "seed": 42, "fold": 1}]),
            "seed_means": seed_means,
            "summary": summary,
            "selective_prediction": sel_df,
            "confusion_matrices": {"Baseline (SVC RBF)": cm, "Feature Engineering": cm},
            "peak_rss_mb": 110.5,
        }

    monkeypatch.setattr(run_dermason_sira_study, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        run_dermason_sira_study,
        "evaluate_dermason_sira_methods_multiseed",
        _fake_multiseed,
    )

    run_dermason_sira_study.main()

    res_dir = tmp_path / "reports" / "results" / "dermason_sira_study"
    fig_dir = tmp_path / "reports" / "figures" / "dermason_sira_study"
    assert (res_dir / "binary_methods_summary.csv").exists()
    assert (res_dir / "multiclass_methods_summary.csv").exists()
    assert (fig_dir / "binary_confusion_matrices.png").exists()
    assert (fig_dir / "multiclass_selective_risk.png").exists()

    meta = json.loads((res_dir / "study_metadata.json").read_text(encoding="utf-8"))
    assert meta["held_out_test_used"] is False
    assert meta["prechecks"]["svc_ovr_argmax_predict_match_ratio"] == 1.0


def test_run_final_evaluation_isolated_with_synthetic_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_synthetic_data_dir(tmp_path, n_train_per_cls=8, n_test_per_cls=3)

    monkeypatch.setattr(run_final_evaluation, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        run_final_evaluation,
        "MODEL_SEARCH_GRIDS",
        {"SVM": {"model__C": [1.0], "model__gamma": ["scale"]}},
    )

    run_final_evaluation.main()

    lock_path = tmp_path / "models" / "final_svm_lock.json"
    model_path = tmp_path / "models" / "final_svm_rbf.joblib"
    meta_path = tmp_path / "models" / "final_svm_metadata.json"
    metrics_path = tmp_path / "reports" / "results" / "final_evaluation" / "final_test_metrics.json"
    cm_fig = tmp_path / "reports" / "figures" / "final_model" / "final_svm_test_confusion_matrix.png"

    assert lock_path.exists()
    assert model_path.exists()
    assert meta_path.exists()
    assert metrics_path.exists()
    assert cm_fig.exists()

    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock_data["locked_before_test_evaluation"] is True

    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_data["model_sha256"] == sha256_file(model_path)

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics_data["n_train"] == 8 * len(CLASS_LABELS)
    assert metrics_data["n_test"] == 3 * len(CLASS_LABELS)
    assert 0.0 <= metrics_data["macro_f1"] <= 1.0
