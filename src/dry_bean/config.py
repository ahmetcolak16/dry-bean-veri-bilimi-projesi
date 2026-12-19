"""Merkezi rastgelelik tohumları, model tanımları ve adil hiperparametre arama uzayları."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Merkezi rastgelelik tohumları (tüm deneylerde tek kaynak)
GLOBAL_SEED: int = 42


@dataclass(frozen=True)
class SeedRegistry:
    """Deney protokolündeki tüm rastgelelik tohumlarını tek noktada tutar."""

    global_seed: int = GLOBAL_SEED
    outer_cv_seed: int = 42
    inner_cv_seed: int = 142
    model_seed: int = 42
    dummy_seed: int = 42
    grouped_perm_cv_seed: int = 42
    grouped_perm_repeat_seed: int = 42


SEEDS = SeedRegistry()

CLASS_LABELS: tuple[str, ...] = (
    "BARBUNYA",
    "BOMBAY",
    "CALI",
    "DERMASON",
    "HOROZ",
    "SEKER",
    "SIRA",
)

PRIMARY_METRIC: str = "macro_f1"
DEFAULT_OUTER_CV_SPLITS: int = 5
DEFAULT_INNER_CV_SPLITS: int = 3
GROUPED_PERM_CORR_THRESHOLD: float = 0.90

# GaussianNB var_smoothing arama aralığı: 1e-11 .. 1e-3 (9 logaritmik nokta)
GAUSSIAN_NB_VAR_SMOOTHING_GRID: list[float] = [float(x) for x in np.logspace(-11, -3, 9)]

# Altı mevcut sınıflandırma algoritması için dengeli hiperparametre arama uzayları (9-16 kombinasyon)
MODEL_SEARCH_GRIDS: dict[str, dict[str, list[Any]]] = {
    "GaussianNB": {
        "model__var_smoothing": GAUSSIAN_NB_VAR_SMOOTHING_GRID,  # 9 kombinasyon
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 11, 15, 21],
        "model__weights": ["uniform", "distance"],  # 12 kombinasyon
    },
    "Decision Tree": {
        "model__max_depth": [6, 10, 15, None],
        "model__min_samples_leaf": [1, 3, 5, 10],  # 16 kombinasyon
    },
    "SVM": {
        "model__C": [0.1, 1.0, 10.0, 50.0],
        "model__gamma": ["scale", 0.01, 0.1],  # 12 kombinasyon
    },
    "Random Forest": {
        "model__n_estimators": [100, 300],
        "model__max_depth": [12, 20, None],
        "model__min_samples_leaf": [1, 3],  # 12 kombinasyon
    },
    "MLP": {
        "model__hidden_layer_sizes": [(64,), (100,), (128, 64)],
        "model__alpha": [1e-4, 1e-3],
        "model__learning_rate_init": [1e-3, 3e-3],  # 12 kombinasyon
    },
}


def build_model_pipelines(seed: int = SEEDS.model_seed, n_jobs: int = -1) -> dict[str, Pipeline]:
    """Altı mevcut algoritma için ön işleme izolasyonlu Pipeline nesnelerini döndürür.

    Not: GaussianNB (B-02) artık StandardScaler ile birlikte Pipeline içindedir;
    böylece var_smoothing * max(var(X)) sabiti tüm özelliklere orantılı etki eder.
    """
    return {
        "GaussianNB": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB()),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier()),
        ]),
        "Decision Tree": Pipeline([
            ("model", DecisionTreeClassifier(random_state=seed)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf")),
        ]),
        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(random_state=seed, n_jobs=n_jobs)),
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            (
                "model",
                MLPClassifier(
                    activation="relu",
                    solver="adam",
                    max_iter=500,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=seed,
                ),
            ),
        ]),
    }


def build_dummy_baselines(seed: int = SEEDS.dummy_seed) -> dict[str, Pipeline]:
    """Basit referans (baseline) modelleri döndürür."""
    return {
        "Dummy (Stratified)": Pipeline([
            ("model", DummyClassifier(strategy="stratified", random_state=seed)),
        ]),
        "Dummy (Most Frequent)": Pipeline([
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
    }


def count_grid_combinations(param_grid: dict[str, list[Any]]) -> int:
    """Bir hiperparametre ızgarasındaki toplam kombinasyon sayısını hesaplar."""
    total = 1
    for values in param_grid.values():
        total *= len(values)
    return total
