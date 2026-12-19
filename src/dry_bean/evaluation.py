"""Ortak Nested Stratified CV değerlendirme altyapısı ve GaussianNB B-02 tanılama araçları."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    CLASS_LABELS,
    DEFAULT_INNER_CV_SPLITS,
    DEFAULT_OUTER_CV_SPLITS,
    MODEL_SEARCH_GRIDS,
    SEEDS,
    build_dummy_baselines,
    build_model_pipelines,
)
from .paths import current_tree_rss_mb as _current_tree_rss_mb


def _measure_single_sample_latency_ms(estimator: Any, X_va: pd.DataFrame, n_samples: int = 20) -> float:
    """Tek örnek tahmin süresini (ms/örnek) sabit sayıda tekil satır çağrısı üzerinden ölçer."""
    k = min(n_samples, len(X_va))
    if k == 0:
        return float("nan")
    t0 = time.perf_counter()
    for i in range(k):
        estimator.predict(X_va.iloc[i : i + 1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / k


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    labels: tuple[str, ...] = CLASS_LABELS,
    fit_time_sec: float = 0.0,
    predict_time_sec: float = 0.0,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Genel ve sınıf bazlı tüm zorunlu metrikleri hesaplar."""
    overall = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "fit_time_sec": float(fit_time_sec),
        "predict_time_sec": float(predict_time_sec),
    }

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0
    )
    per_class = [
        {
            "class": label,
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(s),
        }
        for label, p, r, f, s in zip(labels, p_cls, r_cls, f1_cls, sup_cls, strict=True)
    ]
    return overall, per_class


def generate_shared_outer_splits(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = DEFAULT_OUTER_CV_SPLITS,
    random_state: int = SEEDS.outer_cv_seed,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Tüm modeller için birebir ortak dış Stratified CV bölünmelerini üretir."""
    outer_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(outer_cv.split(X_train, y_train))
    for tr_idx, va_idx in splits:
        if len(set(tr_idx.tolist()) & set(va_idx.tolist())) != 0:
            raise ValueError("Dış CV fold içinde eğitim ve doğrulama indeksleri kesişiyor!")
    return splits


def compare_gaussian_nb_scaling_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = DEFAULT_OUTER_CV_SPLITS,
    random_state: int = SEEDS.outer_cv_seed,
) -> pd.DataFrame:
    """Yalnızca eğitim verisi CV üzerinde ham vs. ölçeklenmiş GaussianNB karşılaştırması (B-02)."""
    splits = generate_shared_outer_splits(X_train, y_train, n_splits=n_splits, random_state=random_state)
    variants = {
        "GaussianNB (Unscaled, default var_smoothing=1e-9)": Pipeline([("model", GaussianNB())]),
        "GaussianNB (StandardScaler, default var_smoothing=1e-9)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB()),
        ]),
    }

    rows: list[dict[str, Any]] = []
    for name, pipe in variants.items():
        fold_metrics: list[dict[str, float]] = []
        for tr_idx, va_idx in splits:
            est = clone(pipe)
            t0 = time.perf_counter()
            est.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            fit_t = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = est.predict(X_train.iloc[va_idx])
            pred_t = time.perf_counter() - t1

            overall, _ = compute_classification_metrics(
                y_train.iloc[va_idx], y_pred, fit_time_sec=fit_t, predict_time_sec=pred_t
            )
            fold_metrics.append(overall)

        df_f = pd.DataFrame(fold_metrics)
        rows.append({
            "Variant": name,
            "Macro_F1_Mean": df_f["macro_f1"].mean(),
            "Macro_F1_Std": df_f["macro_f1"].std(),
            "Balanced_Accuracy_Mean": df_f["balanced_accuracy"].mean(),
            "Balanced_Accuracy_Std": df_f["balanced_accuracy"].std(),
            "Weighted_F1_Mean": df_f["weighted_f1"].mean(),
            "Weighted_F1_Std": df_f["weighted_f1"].std(),
            "Accuracy_Mean": df_f["accuracy"].mean(),
            "Accuracy_Std": df_f["accuracy"].std(),
            "Fit_Time_Mean_Sec": df_f["fit_time_sec"].mean(),
        })
    return pd.DataFrame(rows)


def run_nested_cv_benchmark(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_pipelines: dict[str, Pipeline] | None = None,
    param_grids: dict[str, dict[str, list[Any]]] | None = None,
    dummy_pipelines: dict[str, Pipeline] | None = None,
    outer_splits: int = DEFAULT_OUTER_CV_SPLITS,
    inner_splits: int = DEFAULT_INNER_CV_SPLITS,
    outer_seed: int = SEEDS.outer_cv_seed,
    inner_seed: int = SEEDS.inner_cv_seed,
    n_jobs: int = -1,
    single_sample_trials: int = 20,
    verbose: bool = False,
) -> dict[str, Any]:
    """Ortak dış CV + iç CV hiperparametre ve model ailesi seçimi (Nested Stratified CV).

    Yalnızca X_train / y_train üzerinde çalışır; nihai test seti bu fonksiyona verilmez.
    İç içe paralelliği engellemek için GridSearchCV içindeki model estimator'larında
    n_jobs=1 kullanılır.
    """
    # İç içe paralellikten kaçınmak için estimator düzeyinde n_jobs=1 verilir
    pipelines = model_pipelines if model_pipelines is not None else build_model_pipelines(n_jobs=1)
    grids = param_grids if param_grids is not None else MODEL_SEARCH_GRIDS
    dummies = dummy_pipelines if dummy_pipelines is not None else build_dummy_baselines()

    shared_splits = generate_shared_outer_splits(
        X_train, y_train, n_splits=outer_splits, random_state=outer_seed
    )
    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=inner_seed)

    # Sabit kanonik etiket kodlaması (veri bağımsız şema eşlemesi; sklearn 1.8 MLP early_stopping
    # string etiketlerde np.isnan TypeError verdiği için tamsayı kodları kullanılır)
    label_to_idx = {label: i for i, label in enumerate(CLASS_LABELS)}
    idx_to_label = np.array(CLASS_LABELS)
    y_train_encoded = y_train.map(label_to_idx).to_numpy(dtype=int)

    all_model_names = list(dummies.keys()) + list(pipelines.keys())
    oof_frame = pd.DataFrame({
        "row_index": np.arange(len(X_train)),
        "outer_fold": np.zeros(len(X_train), dtype=int),
        "y_true": y_train.to_numpy(),
    })
    for m_name in all_model_names:
        oof_frame[m_name] = ""
    oof_frame["Nested_Selected_Model_Pred"] = ""

    fold_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    nested_selector_rows: list[dict[str, Any]] = []
    warnings_log: list[dict[str, Any]] = []
    failures_log: list[dict[str, Any]] = []
    peak_rss_mb = _current_tree_rss_mb()

    for fold_id, (tr_idx, va_idx) in enumerate(shared_splits, start=1):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr_enc = y_train_encoded[tr_idx]
        y_va_str = y_train.iloc[va_idx]
        oof_frame.loc[va_idx, "outer_fold"] = fold_id

        if verbose:
            print(f"[Outer Fold {fold_id}/{outer_splits}] train={len(tr_idx)}, val={len(va_idx)}", flush=True)

        # 1. Referans Dummy modelleri
        for dummy_name, dummy_pipe in dummies.items():
            est = clone(dummy_pipe)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                est.fit(X_tr, y_tr_enc)
                fit_t = time.perf_counter() - t0

                t1 = time.perf_counter()
                y_pred = idx_to_label[est.predict(X_va)]
                pred_t = time.perf_counter() - t1
                single_ms = _measure_single_sample_latency_ms(est, X_va, n_samples=single_sample_trials)

            for w in caught:
                warnings_log.append({
                    "model": dummy_name,
                    "fold": fold_id,
                    "category": w.category.__name__,
                    "message": str(w.message),
                })

            peak_rss_mb = max(peak_rss_mb, _current_tree_rss_mb())
            oof_frame.loc[va_idx, dummy_name] = y_pred

            overall, per_cls = compute_classification_metrics(
                y_va_str, y_pred, fit_time_sec=fit_t, predict_time_sec=pred_t
            )
            fold_rows.append({
                "model": dummy_name,
                "fold": fold_id,
                "inner_best_macro_f1": np.nan,
                "best_params": "{}",
                "search_time_sec": 0.0,
                "refit_time_sec": float(fit_t),
                "batch_predict_time_sec": float(pred_t),
                "single_sample_predict_time_ms": float(single_ms),
                **overall,
            })
            for item in per_cls:
                per_class_rows.append({"model": dummy_name, "fold": fold_id, **item})

        # 2. Altı ana model (iç CV ile hiperparametre seçimi + dış CV değerlendirmesi)
        fold_candidates: list[tuple[float, str, dict[str, Any], dict[str, float], np.ndarray]] = []

        for model_name, pipe in pipelines.items():
            grid = grids[model_name]
            search = GridSearchCV(
                estimator=clone(pipe),
                param_grid=grid,
                scoring="f1_macro",
                cv=inner_cv,
                refit=True,
                n_jobs=n_jobs,
                error_score="raise",
            )
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    t0 = time.perf_counter()
                    search.fit(X_tr, y_tr_enc)
                    search_t = time.perf_counter() - t0
                    refit_t = float(getattr(search, "refit_time_", search_t))

                    t1 = time.perf_counter()
                    y_pred = idx_to_label[search.predict(X_va)]
                    pred_t = time.perf_counter() - t1
                    single_ms = _measure_single_sample_latency_ms(
                        search.best_estimator_, X_va, n_samples=single_sample_trials
                    )

                for w in caught:
                    warnings_log.append({
                        "model": model_name,
                        "fold": fold_id,
                        "category": w.category.__name__,
                        "message": str(w.message),
                    })
            except Exception as exc:  # noqa: BLE001
                failures_log.append({"model": model_name, "fold": fold_id, "error": repr(exc)})
                raise

            peak_rss_mb = max(peak_rss_mb, _current_tree_rss_mb())
            oof_frame.loc[va_idx, model_name] = y_pred

            overall, per_cls = compute_classification_metrics(
                y_va_str, y_pred, fit_time_sec=refit_t, predict_time_sec=pred_t
            )
            fold_rows.append({
                "model": model_name,
                "fold": fold_id,
                "inner_best_macro_f1": float(search.best_score_),
                "best_params": str(search.best_params_),
                "search_time_sec": float(search_t),
                "refit_time_sec": float(refit_t),
                "batch_predict_time_sec": float(pred_t),
                "single_sample_predict_time_ms": float(single_ms),
                **overall,
            })
            for item in per_cls:
                per_class_rows.append({"model": model_name, "fold": fold_id, **item})

            fold_candidates.append(
                (float(search.best_score_), model_name, search.best_params_, overall, y_pred)
            )
            if verbose:
                print(
                    f"  - {model_name:14s} | inner_F1={search.best_score_:.4f} | "
                    f"outer_F1={overall['macro_f1']:.4f} | search={search_t:.2f}s | refit={refit_t:.2f}s",
                    flush=True,
                )

        # 3. İç CV skoruna göre model ailesi seçimi (yanlılıktan arındırılmış genel seçim prosedürü)
        best_inner_score, winner_name, winner_params, winner_outer_metrics, winner_pred = max(
            fold_candidates, key=lambda x: x[0]
        )
        oof_frame.loc[va_idx, "Nested_Selected_Model_Pred"] = winner_pred
        nested_selector_rows.append({
            "fold": fold_id,
            "selected_model": winner_name,
            "inner_best_macro_f1": best_inner_score,
            "selected_params": str(winner_params),
            **winner_outer_metrics,
        })

    fold_df = pd.DataFrame(fold_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    nested_selector_df = pd.DataFrame(nested_selector_rows)

    metric_cols = [
        "macro_f1",
        "weighted_f1",
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "fit_time_sec",
        "search_time_sec",
        "refit_time_sec",
        "predict_time_sec",
        "batch_predict_time_sec",
        "single_sample_predict_time_ms",
    ]
    agg_spec: dict[str, tuple[str, str]] = {
        f"{col}_{stat}": (col, stat) for col in metric_cols for stat in ("mean", "std")
    }
    agg_spec["total_search_time_sec"] = ("search_time_sec", "sum")

    summary_df = (
        fold_df.groupby("model", as_index=False)
        .agg(**agg_spec)
        .sort_values(by="macro_f1_mean", ascending=False)
        .reset_index(drop=True)
    )

    per_class_summary_df = (
        per_class_df.groupby(["model", "class"], as_index=False)
        .agg(
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            support_total=("support", "sum"),
        )
    )

    selected_hyperparams_df = fold_df[["model", "fold", "inner_best_macro_f1", "best_params"]].copy()

    return {
        "fold_results": fold_df,
        "summary": summary_df,
        "per_class_summary": per_class_summary_df,
        "selected_hyperparameters": selected_hyperparams_df,
        "oof_predictions": oof_frame,
        "nested_model_selection": nested_selector_df,
        "warnings_log": warnings_log,
        "failures_log": failures_log,
        "peak_rss_mb": float(peak_rss_mb),
    }
