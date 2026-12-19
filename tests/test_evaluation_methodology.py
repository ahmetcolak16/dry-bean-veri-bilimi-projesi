"""Ortak Nested CV değerlendirme metodolojisi, B-02 ve B-10 doğrulama & smoke testleri."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dry_bean.config import (  # noqa: E402
    CLASS_LABELS,
    MODEL_SEARCH_GRIDS,
    SEEDS,
    build_dummy_baselines,
    build_model_pipelines,
    count_grid_combinations,
)
from dry_bean.evaluation import (  # noqa: E402
    compare_gaussian_nb_scaling_cv,
    generate_shared_outer_splits,
    run_nested_cv_benchmark,
)
from dry_bean.grouped_importance import (  # noqa: E402
    cluster_collinear_features,
    compute_grouped_permutation_importance_cv,
)

DATA_DIR = PROJECT_ROOT / "data"


def test_seed_registry_and_fair_hyperparameter_grids() -> None:
    pipelines = build_model_pipelines(n_jobs=1)
    assert set(pipelines.keys()) == {"GaussianNB", "KNN", "Decision Tree", "SVM", "Random Forest", "MLP"}
    assert set(MODEL_SEARCH_GRIDS.keys()) == set(pipelines.keys())

    # GaussianNB artık StandardScaler ile Pipeline içinde olmalıdır (B-02)
    assert "scaler" in pipelines["GaussianNB"].named_steps
    assert pipelines["GaussianNB"].named_steps["scaler"].__class__.__name__ == "StandardScaler"

    # Her ızgara parametresinin ilgili pipeline için geçerli olduğunu ve dengeli boyutta olduğunu doğrula
    for name, pipe in pipelines.items():
        grid = MODEL_SEARCH_GRIDS[name]
        valid_params = set(pipe.get_params().keys())
        for param_key in grid:
            assert param_key in valid_params, f"{name} için geçersiz parametre: {param_key}"
        n_combos = count_grid_combinations(grid)
        assert 9 <= n_combos <= 16, f"{name} bütçesi dengeli aralık dışında: {n_combos}"

    assert SEEDS.outer_cv_seed != SEEDS.inner_cv_seed


def test_shared_outer_cv_splits_identical_and_disjoint() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

    splits_a = generate_shared_outer_splits(X_train, y_train, n_splits=5, random_state=SEEDS.outer_cv_seed)
    splits_b = generate_shared_outer_splits(X_train, y_train, n_splits=5, random_state=SEEDS.outer_cv_seed)

    assert len(splits_a) == 5
    for (tr_a, va_a), (tr_b, va_b) in zip(splits_a, splits_b, strict=True):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)
        assert len(set(tr_a.tolist()) & set(va_a.tolist())) == 0


def test_gaussian_nb_scaling_cv_on_train_only() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

    res = compare_gaussian_nb_scaling_cv(X_train, y_train, n_splits=5, random_state=SEEDS.outer_cv_seed)
    assert len(res) == 2

    unscaled_f1 = float(res.loc[res["Variant"].str.contains("Unscaled"), "Macro_F1_Mean"].iloc[0])
    scaled_f1 = float(res.loc[res["Variant"].str.contains("StandardScaler"), "Macro_F1_Mean"].iloc[0])
    # B-02 doğrulaması: ölçekleme var_smoothing bozulmasını gidererek Macro F1'i belirgin artırır
    assert scaled_f1 > unscaled_f1 + 0.08


def test_nested_cv_smoke_all_models_and_metrics() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

    # Küçük ölçekli stratified smoke alt kümesi (yalnızca X_train içinden, nihai X_test'e dokunmaz)
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=350, stratify=y_train, random_state=SEEDS.global_seed
    )
    X_sub = X_sub.reset_index(drop=True)
    y_sub = y_sub.reset_index(drop=True)

    tiny_grids = {
        "GaussianNB": {"model__var_smoothing": [1e-9, 1e-6]},
        "KNN": {"model__n_neighbors": [3, 5]},
        "Decision Tree": {"model__max_depth": [5, 10]},
        "SVM": {"model__C": [1.0, 5.0]},
        "Random Forest": {"model__n_estimators": [20], "model__max_depth": [8, None]},
        "MLP": {"model__hidden_layer_sizes": [(32,)], "model__alpha": [1e-4, 1e-3]},
    }

    outputs = run_nested_cv_benchmark(
        X_sub,
        y_sub,
        model_pipelines=build_model_pipelines(n_jobs=1),
        param_grids=tiny_grids,
        dummy_pipelines=build_dummy_baselines(),
        outer_splits=2,
        inner_splits=2,
        n_jobs=1,
    )

    summary = outputs["summary"]
    fold_df = outputs["fold_results"]
    per_class = outputs["per_class_summary"]
    nested_sel = outputs["nested_model_selection"]

    # 6 ana model + 2 Dummy referans = 8 model
    assert len(summary) == 8
    assert len(fold_df) == 16  # 8 model x 2 dış fold
    assert len(nested_sel) == 2  # her dış fold için iç CV şampiyonu
    assert set(per_class["class"].unique()) == set(CLASS_LABELS)

    # Tüm zorunlu metrik sütunları ve mean/std istatistikleri mevcut olmalıdır
    required_summary_cols = {
        "macro_f1_mean", "macro_f1_std",
        "weighted_f1_mean", "weighted_f1_std",
        "accuracy_mean", "accuracy_std",
        "balanced_accuracy_mean", "balanced_accuracy_std",
        "macro_precision_mean", "macro_precision_std",
        "macro_recall_mean", "macro_recall_std",
        "fit_time_sec_mean", "predict_time_sec_mean",
    }
    assert required_summary_cols.issubset(set(summary.columns))
    assert (fold_df["fit_time_sec"] >= 0.0).all()
    assert (fold_df["predict_time_sec"] >= 0.0).all()


def test_grouped_permutation_importance_train_only_smoke() -> None:
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()

    mask = y_train.isin(["DERMASON", "SIRA"])
    X_ds = X_train.loc[mask].reset_index(drop=True)
    y_ds = (y_train.loc[mask] == "SIRA").astype(int).reset_index(drop=True)

    # Eğitim verisinde birebir monotonik çiftlerin aynı gruba kümelendiğini doğrula
    groups = cluster_collinear_features(X_ds, corr_threshold=0.90)
    member_sets = [set(m) for m in groups.values()]
    assert any({"Area", "EquivDiameter", "ConvexArea"}.issubset(s) for s in member_sets)
    assert any({"Compactness", "ShapeFactor3"}.issubset(s) for s in member_sets)

    # Küçük alt kümede uçtan uca 2-fold smoke testi
    X_sub, _, y_sub, _ = train_test_split(
        X_ds, y_ds, train_size=300, stratify=y_ds, random_state=SEEDS.global_seed
    )
    X_sub = X_sub.reset_index(drop=True)
    y_sub = y_sub.reset_index(drop=True)

    pipe = Pipeline([
        ("scaler", QuantileTransformer(n_quantiles=100, output_distribution="normal", random_state=SEEDS.model_seed)),
        ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
    ])
    fold_df, summary_df = compute_grouped_permutation_importance_cv(
        pipe, X_sub, y_sub, n_splits=2, n_repeats=3, corr_threshold=0.90
    )
    assert len(fold_df) > 0
    assert {"members", "n_features", "mean_importance", "std_across_folds"}.issubset(set(summary_df.columns))
