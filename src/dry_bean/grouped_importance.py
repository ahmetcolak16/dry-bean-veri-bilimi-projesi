"""Kolinear özellikler için eğitim-içi Spearman kümelemeli gruplanmış permutation importance (B-10)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import GROUPED_PERM_CORR_THRESHOLD, SEEDS


def cluster_collinear_features(
    X_train_fold: pd.DataFrame,
    corr_threshold: float = GROUPED_PERM_CORR_THRESHOLD,
) -> dict[str, list[str]]:
    """Yalnızca eğitim verisi üzerinde Spearman |r| >= corr_threshold özellik grupları oluşturur.

    Monotonik dönüşümlere (ör. Area-EquivDiameter, Compactness-ShapeFactor3) duyarsız olduğu için
    Spearman sıra korelasyonu kullanılır; mesafe metriği d = 1 - |rho_s| olarak tanımlanır.
    """
    cols = list(X_train_fold.columns)
    corr = X_train_fold.corr(method="spearman").abs().to_numpy(copy=True)
    np.fill_diagonal(corr, 1.0)
    dist = np.clip(1.0 - corr, 0.0, 1.0)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)

    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    cluster_ids = fcluster(Z, t=1.0 - corr_threshold, criterion="distance")

    groups_raw: dict[int, list[str]] = {}
    for col, cid in zip(cols, cluster_ids, strict=True):
        groups_raw.setdefault(int(cid), []).append(col)

    # Deterministik adlandırma: her grup alfabetik ilk özelliğine göre sıralanır
    sorted_groups = sorted(groups_raw.values(), key=lambda g: (g[0], len(g)))
    return {
        f"G{idx:02d} ({' + '.join(members)})": members
        for idx, members in enumerate(sorted_groups, start=1)
    }


def compute_grouped_permutation_importance_cv(
    pipeline: Pipeline,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    n_splits: int = 5,
    n_repeats: int = 10,
    corr_threshold: float = GROUPED_PERM_CORR_THRESHOLD,
    cv_seed: int = SEEDS.grouped_perm_cv_seed,
    repeat_seed: int = SEEDS.grouped_perm_repeat_seed,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Her CV fold'unda özellik gruplarını YALNIZCA X_tr_fold üzerinde belirleyerek
    gruplanmış permutation importance (Macro F1 düşüşü) hesaplar.

    Bir gruptaki tüm özellikler aynı satır permütasyon indeksiyle birlikte karıştırılır;
    böylece grup içi korelasyon korunurken hedef değişkenle ortak ilişki kırılır.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)
    rng = np.random.default_rng(repeat_seed)
    fold_rows: list[dict[str, Any]] = []

    for fold_id, (tr_idx, va_idx) in enumerate(cv.split(X_dev, y_dev), start=1):
        X_tr = X_dev.iloc[tr_idx]
        X_va = X_dev.iloc[va_idx]
        y_tr = y_dev.iloc[tr_idx]
        y_va = y_dev.iloc[va_idx]

        # Özellik grupları YALNIZCA eğitim fold'undan öğrenilir (sıfır veri sızıntısı)
        groups = cluster_collinear_features(X_tr, corr_threshold=corr_threshold)

        est = clone(pipeline)
        est.fit(X_tr, y_tr)
        baseline_score = float(f1_score(y_va, est.predict(X_va), average="macro"))

        n_val = len(X_va)
        for group_label, members in groups.items():
            drops: list[float] = []
            for _ in range(n_repeats):
                perm_idx = rng.permutation(n_val)
                X_va_perm = X_va.copy()
                X_va_perm[members] = X_va[members].iloc[perm_idx].to_numpy()
                perm_score = float(f1_score(y_va, est.predict(X_va_perm), average="macro"))
                drops.append(baseline_score - perm_score)

            fold_rows.append({
                "fold": fold_id,
                "group": group_label,
                "n_features": len(members),
                "members": ", ".join(members),
                "baseline_macro_f1": baseline_score,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops)),
            })

    fold_df = pd.DataFrame(fold_rows)
    summary_df = (
        fold_df.groupby(["members", "n_features"], as_index=False)
        .agg(
            folds_present=("fold", "nunique"),
            mean_importance=("importance_mean", "mean"),
            std_across_folds=("importance_mean", "std"),
            mean_repeat_std=("importance_std", "mean"),
        )
        .sort_values(by="mean_importance", ascending=False)
        .reset_index(drop=True)
    )
    return fold_df, summary_df
