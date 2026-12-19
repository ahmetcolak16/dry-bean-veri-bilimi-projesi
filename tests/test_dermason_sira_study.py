"""Dermason–Sıra yeniden geliştirilen deneylerinin (B-03 & B-04) birim ve smoke testleri."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dry_bean.config import SEEDS  # noqa: E402
from dry_bean.dermason_sira import (  # noqa: E402
    DERMASON_LABEL,
    SIRA_LABEL,
    AmbiguousSampleWeightingClassifier,
    BoundaryCleaningClassifier,
    FeatureEngineeringTransformer,
    NestedThresholdTunedClassifier,
    compute_selective_prediction_metrics,
    evaluate_dermason_sira_methods_multiseed,
)

DATA_DIR = PROJECT_ROOT / "data"


def test_feature_engineering_transformer_no_exact_duplicates() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv").head(50)
    fe = FeatureEngineeringTransformer()
    Xt = fe.fit_transform(X_train)
    assert Xt.shape[1] == 16 + 17
    # Birebir cebirsel özdeşler dışarıda bırakılmış olmalıdır
    for excluded in ("Major_Minor_Ratio", "Area_Sqrt", "Area_ConvexArea_Ratio"):
        assert excluded not in Xt.columns
    assert Xt.isna().sum().sum() == 0


def test_boundary_cleaning_and_suppression_never_drop_validation_samples() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
    mask = y_train.isin([DERMASON_LABEL, SIRA_LABEL])
    X_ds = X_train.loc[mask].reset_index(drop=True)
    y_ds = (y_train.loc[mask] == SIRA_LABEL).astype(int).reset_index(drop=True)

    X_sub, _, y_sub, _ = train_test_split(
        X_ds, y_ds, train_size=260, stratify=y_ds, random_state=SEEDS.global_seed
    )
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_sub.reset_index(drop=True),
        y_sub.reset_index(drop=True),
        test_size=0.25,
        stratify=y_sub,
        random_state=SEEDS.global_seed,
    )

    bc = BoundaryCleaningClassifier(removal_quantile=0.10, inner_splits=2, random_state=42)
    bc.fit(X_tr, y_tr)
    pred_bc = bc.predict(X_va)
    assert len(pred_bc) == len(y_va)
    assert 0 <= bc.removed_train_count_ < len(X_tr)

    aw = AmbiguousSampleWeightingClassifier(ambiguous_quantile=0.10, downweight_factor=0.35, inner_splits=2, random_state=42)
    aw.fit(X_tr, y_tr)
    pred_aw = aw.predict(X_va)
    assert len(pred_aw) == len(y_va)
    assert aw.downweighted_train_count_ > 0

    tt = NestedThresholdTunedClassifier(inner_splits=2, n_thresholds=11, random_state=42)
    tt.fit(X_tr, y_tr)
    pred_tt = tt.predict(X_va)
    assert len(pred_tt) == len(y_va)


def test_selective_prediction_coverage_and_risk_invariants() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 0, 1])
    margins = np.array([1.2, 0.1, 0.9, 0.2, 0.8, 1.5])
    df = compute_selective_prediction_metrics(y_true, y_pred, margins, margin_thresholds=(0.0, 0.5, 1.0))

    # tau=0.0 -> tam kapsam
    row0 = df.loc[df["margin_threshold"] == 0.0].iloc[0]
    assert np.isclose(row0["coverage"], 1.0)
    assert np.isclose(row0["selective_risk"], 2 / 6)
    assert row0["abstained_count"] == 0

    # tau=0.5 -> düşük marjlı 2 hata dışarıda, kalan 4 örnek doğru -> selective_risk = 0.0, coverage = 4/6
    row5 = df.loc[df["margin_threshold"] == 0.5].iloc[0]
    assert np.isclose(row5["coverage"], 4 / 6)
    assert np.isclose(row5["selective_risk"], 0.0)
    assert row5["abstained_count"] == 2


def test_multiseed_study_smoke_binary_and_multiclass() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

    # 1. İkili Dermason–Sıra smoke testi (2 tohum x 2 fold, küçük alt küme)
    mask = y_train.isin([DERMASON_LABEL, SIRA_LABEL])
    X_ds = X_train.loc[mask].reset_index(drop=True)
    y_ds = (y_train.loc[mask] == SIRA_LABEL).astype(int).reset_index(drop=True)
    X_b, _, y_b, _ = train_test_split(X_ds, y_ds, train_size=220, stratify=y_ds, random_state=42)

    bin_out = evaluate_dermason_sira_methods_multiseed(
        X_b.reset_index(drop=True),
        y_b.reset_index(drop=True),
        task_mode="binary",
        seeds=(42, 52),
        n_outer_splits=2,
        n_inner_splits=2,
        n_thresholds=9,
        n_jobs=1,
    )
    required_cols = {
        "method", "macro_f1_mean", "weighted_f1_mean", "accuracy_mean",
        "dermason_f1_mean", "sira_f1_mean",
        "dermason_to_sira_errors_mean", "sira_to_dermason_errors_mean",
        "delta_macro_f1_mean", "positive_seed_ratio", "positive_fold_ratio",
        "fit_time_sec_mean", "predict_time_sec_mean",
    }
    assert required_cols.issubset(set(bin_out["summary"].columns))
    assert len(bin_out["summary"]) == 5
    assert len(bin_out["fold_results"]) == 5 * 2 * 2
    assert not bin_out["selective_prediction"].empty

    # 2. Yedi sınıflı smoke testi (2 tohum x 2 fold, küçük alt küme)
    X_m, _, y_m, _ = train_test_split(X_train, y_train, train_size=300, stratify=y_train, random_state=42)
    mc_out = evaluate_dermason_sira_methods_multiseed(
        X_m.reset_index(drop=True),
        y_m.reset_index(drop=True),
        task_mode="multiclass",
        seeds=(42, 52),
        n_outer_splits=2,
        n_inner_splits=2,
        n_thresholds=9,
        n_jobs=1,
    )
    assert required_cols.issubset(set(mc_out["summary"].columns))
    assert len(mc_out["summary"]) == 5
    assert len(mc_out["fold_results"]) == 5 * 2 * 2
    assert set(mc_out["fold_results"]["task_mode"].unique()) == {"multiclass"}
