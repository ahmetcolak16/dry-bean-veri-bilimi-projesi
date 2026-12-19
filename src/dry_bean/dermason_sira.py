"""Dermason–Sıra karışıklık araştırması için sızıntısız, modüler deney bileşenleri (B-03 & B-04).

Not: Önceki çalışmada kodu depoda bulunmayan deneylerin (hard_removal, soft_downweight,
weighting + threshold, genel FE karşılaştırması) özgün parametreleri kesin olarak
bilinmemektedir. Bu modüldeki uygulamalar, aynı bilimsel hedeflere yönelik, tamamen
sızıntısız ve tekrarlanabilir yeni tasarımlardır; eski deneylerin birebir kopyası değildir.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC

from .config import CLASS_LABELS, SEEDS
from .paths import current_tree_rss_mb as _current_tree_rss_mb

MULTISEED_LIST: tuple[int, ...] = (42, 52, 62, 72, 82)
DERMASON_LABEL = "DERMASON"
SIRA_LABEL = "SIRA"


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Satır-bazlı deterministik geometrik özellikler üretir (istatistik öğrenmez).

    Veri setinde zaten birebir cebirsel özdeşi bulunan 3 sütun
    (Major_Minor_Ratio == AspectRation, Area_Sqrt ~ EquivDiameter,
    Area_ConvexArea_Ratio == Solidity) kasıtlı olarak dışarıda bırakılmıştır.
    """

    def __init__(self, eps: float = 1e-9) -> None:
        self.eps = eps

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureEngineeringTransformer:
        self.feature_names_in_ = list(X.columns) if isinstance(X, pd.DataFrame) else None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineeringTransformer pandas.DataFrame bekler.")
        df = X.copy()
        eps = self.eps
        df["Area_Perimeter_Ratio"] = df["Area"] / (df["Perimeter"] + eps)
        df["Perimeter_Area_Ratio"] = df["Perimeter"] / (df["Area"] + eps)
        df["Compact_Round"] = df["Compactness"] * df["roundness"]
        df["Compact_Solidity"] = df["Compactness"] * df["Solidity"]
        df["Round_Solidity"] = df["roundness"] * df["Solidity"]
        df["Eccentricity_Aspect"] = df["Eccentricity"] * df["AspectRation"]
        df["Major_Minor_Product"] = df["MajorAxisLength"] * df["MinorAxisLength"]
        df["Perimeter_Sqrt"] = np.sqrt(np.maximum(df["Perimeter"], 0.0))
        df["Area_Log"] = np.log1p(np.maximum(df["Area"], 0.0))
        df["Perimeter_Log"] = np.log1p(np.maximum(df["Perimeter"], 0.0))
        df["MajorAxis_Log"] = np.log1p(np.maximum(df["MajorAxisLength"], 0.0))
        df["MinorAxis_Log"] = np.log1p(np.maximum(df["MinorAxisLength"], 0.0))
        df["SF1_SF2_Ratio"] = df["ShapeFactor1"] / (df["ShapeFactor2"] + eps)
        df["SF3_SF4_Ratio"] = df["ShapeFactor3"] / (df["ShapeFactor4"] + eps)
        df["SF1_Compact"] = df["ShapeFactor1"] * df["Compactness"]
        df["SF2_Round"] = df["ShapeFactor2"] * df["roundness"]
        df["SF3_Eccentricity"] = df["ShapeFactor3"] * df["Eccentricity"]
        return df


def _compute_inner_oof_margins(
    base_estimator: Pipeline,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    inner_splits: int = 3,
    random_state: int = SEEDS.inner_cv_seed,
) -> tuple[np.ndarray, np.ndarray]:
    """Yalnızca eğitim verisi (X_tr, y_tr) içinde out-of-fold karar marjı ve tahmin üretir."""
    cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
    n = len(X_tr)
    oof_margin = np.zeros(n, dtype=float)
    oof_pred = np.empty(n, dtype=y_tr.dtype)

    for tr_i, va_i in cv.split(X_tr, y_tr):
        est = clone(base_estimator)
        est.fit(X_tr.iloc[tr_i], y_tr[tr_i])
        scores = est.decision_function(X_tr.iloc[va_i])
        if scores.ndim == 1:
            oof_margin[va_i] = np.abs(scores)
            oof_pred[va_i] = (scores >= 0.0).astype(y_tr.dtype)
        else:
            sorted_s = np.sort(scores, axis=1)
            oof_margin[va_i] = sorted_s[:, -1] - sorted_s[:, -2]
            oof_pred[va_i] = est.classes_[np.argmax(scores, axis=1)]
    return oof_margin, oof_pred


class BoundaryCleaningClassifier(BaseEstimator, ClassifierMixin):
    """Yalnızca eğitim verisindeki en belirsiz sınır örneklerini çıkaran (hard_removal) sarmalayıcı.

    Doğrulama / test örnekleri kesinlikle silinmez veya filtrelenmez.
    """

    def __init__(
        self,
        base_estimator: Pipeline | None = None,
        removal_quantile: float = 0.05,
        only_misclassified: bool = True,
        inner_splits: int = 3,
        random_state: int = SEEDS.inner_cv_seed,
    ) -> None:
        self.base_estimator = base_estimator
        self.removal_quantile = removal_quantile
        self.only_misclassified = only_misclassified
        self.inner_splits = inner_splits
        self.random_state = random_state

    def _make_base(self) -> Pipeline:
        if self.base_estimator is not None:
            return clone(self.base_estimator)
        return Pipeline([
            ("scaler", QuantileTransformer(output_distribution="normal", random_state=self.random_state)),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ])

    def fit(self, X: pd.DataFrame, y: Any) -> BoundaryCleaningClassifier:
        y_arr = np.asarray(y)
        base = self._make_base()
        oof_margin, oof_pred = _compute_inner_oof_margins(
            base, X, y_arr, inner_splits=self.inner_splits, random_state=self.random_state
        )

        if self.removal_quantile <= 0.0:
            keep_mask = np.ones(len(X), dtype=bool)
        else:
            cutoff = float(np.quantile(oof_margin, self.removal_quantile))
            if self.only_misclassified:
                remove_mask = (oof_pred != y_arr) & (oof_margin <= cutoff)
            else:
                remove_mask = oof_margin <= cutoff
            keep_mask = ~remove_mask
            # Güvenlik: her sınıftan en az 2 örnek kalmasını garanti et
            if len(np.unique(y_arr[keep_mask])) < len(np.unique(y_arr)):
                keep_mask = np.ones(len(X), dtype=bool)

        self.removed_train_count_ = int((~keep_mask).sum())
        self.removed_train_ratio_ = float(self.removed_train_count_ / len(X))
        self.estimator_ = self._make_base()
        self.estimator_.fit(X.iloc[keep_mask], y_arr[keep_mask])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(X)

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.decision_function(X)


class AmbiguousSampleWeightingClassifier(BaseEstimator, ClassifierMixin):
    """Yalnızca eğitim verisindeki belirsiz sınır örneklerinin ağırlığını azaltan (soft_downweight) sarmalayıcı.

    Doğrulama / test örnekleri kesinlikle değiştirilmez veya değerlendirme dışı bırakılmaz.
    """

    def __init__(
        self,
        base_estimator: Pipeline | None = None,
        ambiguous_quantile: float = 0.10,
        downweight_factor: float = 0.35,
        inner_splits: int = 3,
        random_state: int = SEEDS.inner_cv_seed,
    ) -> None:
        self.base_estimator = base_estimator
        self.ambiguous_quantile = ambiguous_quantile
        self.downweight_factor = downweight_factor
        self.inner_splits = inner_splits
        self.random_state = random_state

    def _make_base(self) -> Pipeline:
        if self.base_estimator is not None:
            return clone(self.base_estimator)
        return Pipeline([
            ("scaler", QuantileTransformer(output_distribution="normal", random_state=self.random_state)),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ])

    def fit(self, X: pd.DataFrame, y: Any) -> AmbiguousSampleWeightingClassifier:
        y_arr = np.asarray(y)
        base = self._make_base()
        oof_margin, _ = _compute_inner_oof_margins(
            base, X, y_arr, inner_splits=self.inner_splits, random_state=self.random_state
        )

        weights = np.ones(len(X), dtype=float)
        if self.ambiguous_quantile > 0.0:
            cutoff = float(np.quantile(oof_margin, self.ambiguous_quantile))
            ambiguous_mask = oof_margin <= cutoff
            weights[ambiguous_mask] = self.downweight_factor
            self.downweighted_train_count_ = int(ambiguous_mask.sum())
        else:
            self.downweighted_train_count_ = 0

        self.estimator_ = self._make_base()
        self.estimator_.fit(X, y_arr, model__sample_weight=weights)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(X)

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.decision_function(X)


class NestedThresholdTunedClassifier(BaseEstimator, ClassifierMixin):
    """Yalnızca eğitim verisi içindeki CV üzerinden karar eşiği seçen sarmalayıcı.

    - İkili problemde: decision_function >= tau* (Macro F1 maksimizasyonu)
    - 7 sınıflı problemde: yalnızca top-2 sınıfı {DERMASON, SIRA} olan örneklerde
      pairwise skor farkına delta* ötelemesi uygular (diğer 5 sınıfa dokunmaz).
    """

    def __init__(
        self,
        base_estimator: Pipeline | None = None,
        inner_splits: int = 3,
        n_thresholds: int = 41,
        threshold_bound: float = 1.0,
        random_state: int = SEEDS.inner_cv_seed,
    ) -> None:
        self.base_estimator = base_estimator
        self.inner_splits = inner_splits
        self.n_thresholds = n_thresholds
        self.threshold_bound = threshold_bound
        self.random_state = random_state

    def _make_base(self) -> Pipeline:
        if self.base_estimator is not None:
            return clone(self.base_estimator)
        return Pipeline([
            ("scaler", QuantileTransformer(output_distribution="normal", random_state=self.random_state)),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ])

    @staticmethod
    def _apply_multiclass_ds_shift(
        scores: np.ndarray, classes: np.ndarray, delta: float
    ) -> np.ndarray:
        adj = scores.copy()
        d_idx = int(np.where(classes == DERMASON_LABEL)[0][0])
        s_idx = int(np.where(classes == SIRA_LABEL)[0][0])
        top2 = np.argsort(scores, axis=1)[:, -2:]
        is_ds_pair = ((top2[:, 0] == d_idx) & (top2[:, 1] == s_idx)) | (
            (top2[:, 0] == s_idx) & (top2[:, 1] == d_idx)
        )
        adj[is_ds_pair, s_idx] += delta
        return classes[np.argmax(adj, axis=1)]

    def fit(self, X: pd.DataFrame, y: Any) -> NestedThresholdTunedClassifier:
        y_arr = np.asarray(y)
        cv = StratifiedKFold(n_splits=self.inner_splits, shuffle=True, random_state=self.random_state)
        grid = np.linspace(-self.threshold_bound, self.threshold_bound, self.n_thresholds)

        # İç OOF karar skorlarını topla
        oof_scores_list: list[tuple[np.ndarray, np.ndarray]] = []
        classes_ref: np.ndarray | None = None
        for tr_i, va_i in cv.split(X, y_arr):
            est = self._make_base()
            est.fit(X.iloc[tr_i], y_arr[tr_i])
            classes_ref = est.classes_
            oof_scores_list.append((va_i, est.decision_function(X.iloc[va_i])))

        assert classes_ref is not None
        is_binary = len(classes_ref) == 2

        best_thr = 0.0
        best_score = -1.0
        for thr in grid:
            fold_f1s = []
            for va_i, sc in oof_scores_list:
                if is_binary:
                    pred = classes_ref[(sc >= thr).astype(int)]
                else:
                    pred = self._apply_multiclass_ds_shift(sc, classes_ref, float(thr))
                fold_f1s.append(f1_score(y_arr[va_i], pred, average="macro", zero_division=0))
            mean_f1 = float(np.mean(fold_f1s))
            if (mean_f1 > best_score + 1e-12) or (
                abs(mean_f1 - best_score) <= 1e-12 and abs(thr) < abs(best_thr)
            ):
                best_score = mean_f1
                best_thr = float(thr)

        self.selected_threshold_ = best_thr
        self.inner_best_macro_f1_ = best_score
        self.estimator_ = self._make_base()
        self.estimator_.fit(X, y_arr)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        sc = self.estimator_.decision_function(X)
        if len(self.classes_) == 2:
            return self.classes_[(sc >= self.selected_threshold_).astype(int)]
        return self._apply_multiclass_ds_shift(sc, self.classes_, self.selected_threshold_)

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.decision_function(X)


def compute_selective_prediction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    decision_margins: np.ndarray,
    margin_thresholds: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0),
) -> pd.DataFrame:
    """Tahminden kaçınma (abstention) için coverage ve selective risk metriklerini ayrı hesaplar.

    NOT: Seçici doğruluk hiçbir zaman tam-kapsam (coverage=1.0) doğruluğu olarak sunulmaz.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    margins = np.asarray(decision_margins, dtype=float)
    n_total = len(y_true_arr)

    rows = []
    for tau in margin_thresholds:
        covered = margins >= tau
        n_cov = int(covered.sum())
        coverage = float(n_cov / n_total) if n_total > 0 else 0.0
        n_abs = n_total - n_cov
        if n_cov > 0:
            cov_acc = float(accuracy_score(y_true_arr[covered], y_pred_arr[covered]))
            selective_risk = 1.0 - cov_acc
            cov_macro_f1 = float(f1_score(y_true_arr[covered], y_pred_arr[covered], average="macro", zero_division=0))
        else:
            cov_acc = float("nan")
            selective_risk = float("nan")
            cov_macro_f1 = float("nan")
        rows.append({
            "margin_threshold": float(tau),
            "coverage": coverage,
            "selective_risk": selective_risk,
            "covered_accuracy": cov_acc,
            "covered_macro_f1": cov_macro_f1,
            "covered_count": n_cov,
            "abstained_count": n_abs,
        })
    return pd.DataFrame(rows)


def nadeau_bengio_corrected_ttest(
    deltas: np.ndarray,
    n_splits: int = 5,
) -> tuple[float, float]:
    """Tekrarlı K-katlı CV bağımlılığını düzelten Nadeau & Bengio (2003) eşleştirilmiş t-testi.

    Var_corr = (1/M + n_val/n_train) * s^2, burada n_val/n_train = 1/(K-1).
    """
    arr = np.asarray(deltas, dtype=float)
    m = len(arr)
    if m < 2:
        return float("nan"), float("nan")
    mean_d = float(np.mean(arr))
    var_d = float(np.var(arr, ddof=1))
    if var_d <= 0.0:
        return (0.0, 1.0) if abs(mean_d) <= 1e-15 else (float(np.sign(mean_d) * np.inf), 0.0)
    corr_var = (1.0 / m + 1.0 / (n_splits - 1)) * var_d
    t_stat = mean_d / float(np.sqrt(corr_var))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=m - 1))
    return float(t_stat), p_val


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Çoklu karşılaştırmalar için Holm-Bonferroni p-değeri düzeltmesi."""
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: (np.isnan(x[1]), x[1]))
    adjusted = [float("nan")] * n
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if np.isnan(p):
            adjusted[orig_idx] = float("nan")
        else:
            val = min(1.0, p * (n - rank))
            running_max = max(running_max, val)
            adjusted[orig_idx] = running_max
    return adjusted


def compute_ds_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_mode: str,
    fit_time_sec: float,
    predict_time_sec: float,
) -> dict[str, float | int]:
    """İkili veya 7 sınıflı görevde tüm zorunlu Dermason–Sıra ve genel metrikleri hesaplar."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    if task_mode == "binary":
        d_label, s_label = 0, 1
    else:
        d_label, s_label = DERMASON_LABEL, SIRA_LABEL

    p_d = float(precision_score(y_t == d_label, y_p == d_label, zero_division=0))
    r_d = float(recall_score(y_t == d_label, y_p == d_label, zero_division=0))
    f1_d = float(f1_score(y_t == d_label, y_p == d_label, zero_division=0))

    p_s = float(precision_score(y_t == s_label, y_p == s_label, zero_division=0))
    r_s = float(recall_score(y_t == s_label, y_p == s_label, zero_division=0))
    f1_s = float(f1_score(y_t == s_label, y_p == s_label, zero_division=0))

    d_to_s = int(np.sum((y_t == d_label) & (y_p == s_label)))
    s_to_d = int(np.sum((y_t == s_label) & (y_p == d_label)))
    total_err = int(np.sum(y_t != y_p))

    return {
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y_t, y_p)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p)),
        "dermason_precision": p_d,
        "dermason_recall": r_d,
        "dermason_f1": f1_d,
        "sira_precision": p_s,
        "sira_recall": r_s,
        "sira_f1": f1_s,
        "dermason_to_sira_errors": d_to_s,
        "sira_to_dermason_errors": s_to_d,
        "total_errors": total_err,
        "fit_time_sec": float(fit_time_sec),
        "predict_time_sec": float(predict_time_sec),
    }


def build_dermason_sira_method_specs(
    task_mode: str = "binary",
    inner_splits: int = 3,
    n_thresholds: int = 41,
    random_state: int = SEEDS.model_seed,
) -> dict[str, tuple[BaseEstimator, dict[str, list[Any]]]]:
    """5 yeniden geliştirilen yöntem (+ Baseline) için estimator ve iç CV ızgaralarını döndürür."""
    scaler_step = (
        ("scaler", QuantileTransformer(output_distribution="normal", random_state=random_state))
        if task_mode == "binary"
        else ("scaler", StandardScaler())
    )
    svc_c = 1.0 if task_mode == "binary" else 10.0

    def _base_pipe() -> Pipeline:
        return Pipeline([scaler_step, ("model", SVC(kernel="rbf", C=svc_c, gamma="scale"))])

    fe_pipe = Pipeline([
        ("fe", FeatureEngineeringTransformer()),
        scaler_step,
        ("model", SVC(kernel="rbf", C=svc_c, gamma="scale")),
    ])

    return {
        "Baseline (SVC RBF)": (_base_pipe(), {}),
        "Feature Engineering": (fe_pipe, {}),
        "Boundary Cleaning (Hard Removal)": (
            BoundaryCleaningClassifier(
                base_estimator=_base_pipe(),
                only_misclassified=True,
                inner_splits=inner_splits,
                random_state=random_state,
            ),
            {"removal_quantile": [0.02, 0.05, 0.10]},
        ),
        "Ambiguous Suppression (Soft Downweight)": (
            AmbiguousSampleWeightingClassifier(
                base_estimator=_base_pipe(),
                inner_splits=inner_splits,
                random_state=random_state,
            ),
            {"ambiguous_quantile": [0.05, 0.10], "downweight_factor": [0.25, 0.50]},
        ),
        "Threshold Tuning (Nested CV)": (
            NestedThresholdTunedClassifier(
                base_estimator=_base_pipe(),
                inner_splits=inner_splits,
                n_thresholds=n_thresholds,
                threshold_bound=1.0 if task_mode == "binary" else 0.5,
                random_state=random_state,
            ),
            {},
        ),
    }


def evaluate_dermason_sira_methods_multiseed(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    task_mode: str = "binary",
    seeds: tuple[int, ...] = MULTISEED_LIST,
    n_outer_splits: int = 5,
    n_inner_splits: int = 3,
    n_thresholds: int = 41,
    n_jobs: int = 1,
    method_specs: dict[str, tuple[BaseEstimator, dict[str, list[Any]]]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Tüm yöntemleri ortak dış CV bölünmeleri ve çoklu tohumlar üzerinde değerlendirir.

    Yalnızca X_train içinden türetilen geliştirme verisi (X_dev, y_dev) kullanılır.
    """
    specs = (
        method_specs
        if method_specs is not None
        else build_dermason_sira_method_specs(
            task_mode=task_mode,
            inner_splits=n_inner_splits,
            n_thresholds=n_thresholds,
            random_state=SEEDS.model_seed,
        )
    )
    y_arr = y_dev.to_numpy()

    fold_rows: list[dict[str, Any]] = []
    selective_rows: list[pd.DataFrame] = []
    cm_labels = [0, 1] if task_mode == "binary" else list(CLASS_LABELS)
    agg_cms: dict[str, np.ndarray] = {m: np.zeros((len(cm_labels), len(cm_labels)), dtype=int) for m in specs}
    peak_rss_mb = _current_tree_rss_mb()

    for seed in seeds:
        outer_cv = StratifiedKFold(n_splits=n_outer_splits, shuffle=True, random_state=seed)
        shared_splits = list(outer_cv.split(X_dev, y_arr))
        inner_cv = StratifiedKFold(n_splits=n_inner_splits, shuffle=True, random_state=seed + 100)

        for fold_id, (tr_idx, va_idx) in enumerate(shared_splits, start=1):
            X_tr, X_va = X_dev.iloc[tr_idx], X_dev.iloc[va_idx]
            y_tr, y_va = y_arr[tr_idx], y_arr[va_idx]

            baseline_macro_f1: float | None = None

            for method_name, (estimator, param_grid) in specs.items():
                t0 = time.perf_counter()
                if param_grid:
                    search = GridSearchCV(
                        estimator=clone(estimator),
                        param_grid=param_grid,
                        scoring="f1_macro",
                        cv=inner_cv,
                        refit=True,
                        n_jobs=n_jobs,
                        error_score="raise",
                    )
                    search.fit(X_tr, y_tr)
                    fitted = search.best_estimator_
                    chosen_params = str(search.best_params_)
                else:
                    fitted = clone(estimator)
                    fitted.fit(X_tr, y_tr)
                    chosen_params = (
                        f"{{'selected_threshold': {getattr(fitted, 'selected_threshold_', 0.0):.4f}}}"
                        if hasattr(fitted, "selected_threshold_")
                        else "{}"
                    )
                fit_t = time.perf_counter() - t0

                t1 = time.perf_counter()
                y_pred = fitted.predict(X_va)
                pred_t = time.perf_counter() - t1

                # Doğrulama setinden hiçbir örnek çıkarılmadığını garanti et
                assert len(y_pred) == len(y_va)
                peak_rss_mb = max(peak_rss_mb, _current_tree_rss_mb())
                agg_cms[method_name] += confusion_matrix(y_va, y_pred, labels=cm_labels)

                metrics = compute_ds_metrics(y_va, y_pred, task_mode=task_mode, fit_time_sec=fit_t, predict_time_sec=pred_t)
                if method_name == "Baseline (SVC RBF)":
                    baseline_macro_f1 = float(metrics["macro_f1"])
                    # Seçici tahmin (coverage vs selective risk) referans eğrisi
                    raw_scores = fitted.decision_function(X_va)
                    if raw_scores.ndim == 1:
                        margins = np.abs(raw_scores)
                    else:
                        s_sorted = np.sort(raw_scores, axis=1)
                        margins = s_sorted[:, -1] - s_sorted[:, -2]
                    sel_df = compute_selective_prediction_metrics(y_va, y_pred, margins)
                    sel_df["seed"] = seed
                    sel_df["fold"] = fold_id
                    selective_rows.append(sel_df)

                base_ref = baseline_macro_f1 if baseline_macro_f1 is not None else float(metrics["macro_f1"])
                delta_f1 = float(metrics["macro_f1"]) - base_ref
                delta_pct = (delta_f1 / base_ref * 100.0) if base_ref > 0 else 0.0
                fold_rows.append({
                    "task_mode": task_mode,
                    "seed": seed,
                    "fold": fold_id,
                    "method": method_name,
                    "selected_params": chosen_params,
                    "delta_macro_f1_vs_baseline": delta_f1,
                    "delta_macro_f1_pct": delta_pct,
                    **metrics,
                })

    fold_df = pd.DataFrame(fold_rows)

    # Tohum bazlı ortalama delta (kararlılık ölçümü)
    seed_means = (
        fold_df.groupby(["method", "seed"], as_index=False)["delta_macro_f1_vs_baseline"].mean()
    )
    seed_stability = (
        seed_means.groupby("method", as_index=False)
        .agg(
            positive_seed_count=("delta_macro_f1_vs_baseline", lambda s: int((s > 0).sum())),
            total_seed_count=("delta_macro_f1_vs_baseline", "count"),
            seed_delta_std=("delta_macro_f1_vs_baseline", "std"),
        )
    )
    seed_stability["positive_seed_ratio"] = (
        seed_stability["positive_seed_count"] / seed_stability["total_seed_count"]
    )

    # Nadeau-Bengio düzeltilmiş eşleştirilmiş t-testi + Holm-Bonferroni çoklu karşılaştırma düzeltmesi
    stat_rows = []
    non_base_methods = [m for m in specs if m != "Baseline (SVC RBF)"]
    raw_pvals = []
    for m in non_base_methods:
        deltas = fold_df.loc[fold_df["method"] == m, "delta_macro_f1_vs_baseline"].to_numpy()
        t_stat, p_val = nadeau_bengio_corrected_ttest(deltas, n_splits=n_outer_splits)
        raw_pvals.append(p_val)
        stat_rows.append({"method": m, "nb_t_stat": t_stat, "nb_p_value": p_val})
    adj_pvals = holm_bonferroni_adjust(raw_pvals)
    for row, ap in zip(stat_rows, adj_pvals, strict=True):
        row["nb_p_holm"] = ap
    stat_rows.append({"method": "Baseline (SVC RBF)", "nb_t_stat": 0.0, "nb_p_value": np.nan, "nb_p_holm": np.nan})
    stat_df = pd.DataFrame(stat_rows)

    summary_df = (
        fold_df.groupby("method", as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_std=("weighted_f1", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_std=("balanced_accuracy", "std"),
            dermason_precision_mean=("dermason_precision", "mean"),
            dermason_recall_mean=("dermason_recall", "mean"),
            dermason_f1_mean=("dermason_f1", "mean"),
            sira_precision_mean=("sira_precision", "mean"),
            sira_recall_mean=("sira_recall", "mean"),
            sira_f1_mean=("sira_f1", "mean"),
            dermason_to_sira_errors_mean=("dermason_to_sira_errors", "mean"),
            sira_to_dermason_errors_mean=("sira_to_dermason_errors", "mean"),
            total_errors_mean=("total_errors", "mean"),
            delta_macro_f1_mean=("delta_macro_f1_vs_baseline", "mean"),
            delta_macro_f1_std=("delta_macro_f1_vs_baseline", "std"),
            delta_macro_f1_pct_mean=("delta_macro_f1_pct", "mean"),
            positive_fold_count=("delta_macro_f1_vs_baseline", lambda s: int((s > 0).sum())),
            total_fold_count=("delta_macro_f1_vs_baseline", "count"),
            fit_time_sec_mean=("fit_time_sec", "mean"),
            predict_time_sec_mean=("predict_time_sec", "mean"),
        )
        .merge(seed_stability, on="method", how="left")
        .merge(stat_df, on="method", how="left")
        .sort_values(by="macro_f1_mean", ascending=False)
        .reset_index(drop=True)
    )
    summary_df["positive_fold_ratio"] = summary_df["positive_fold_count"] / summary_df["total_fold_count"]

    selective_df = (
        pd.concat(selective_rows, ignore_index=True)
        .groupby("margin_threshold", as_index=False)
        .agg(
            coverage_mean=("coverage", "mean"),
            coverage_std=("coverage", "std"),
            selective_risk_mean=("selective_risk", "mean"),
            selective_risk_std=("selective_risk", "std"),
            covered_accuracy_mean=("covered_accuracy", "mean"),
            covered_macro_f1_mean=("covered_macro_f1", "mean"),
            abstained_count_mean=("abstained_count", "mean"),
        )
        if selective_rows
        else pd.DataFrame()
    )

    return {
        "fold_results": fold_df,
        "seed_means": seed_means,
        "summary": summary_df,
        "selective_prediction": selective_df,
        "confusion_matrices": agg_cms,
        "peak_rss_mb": float(peak_rss_mb),
    }
