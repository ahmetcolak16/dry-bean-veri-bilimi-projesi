"""Nihai SVM (RBF) modelinin kilitli hiperparametre seçimi ve tek seferlik test değerlendirmesi.

Akış:
1. Yalnızca X_train / y_train üzerinde 5-katlı Stratified CV (Macro F1) ile
   ana 5x5 Nested CV'deki birebir aynı SVM ızgarasından en iyi hiperparametreler seçilir.
2. Veri dosyalarının SHA-256 özetleri ve seçilen yapılandırma test seti açılmadan
   önce models/final_svm_lock.json dosyasına kilitlenir.
3. Kilitli model X_train'in tamamıyla eğitilir, joblib ile kaydedilir ve
   X_test / y_test üzerinde tek seferlik değerlendirme gerçekleştirilir.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dry_bean.config import CLASS_LABELS, MODEL_SEARCH_GRIDS, SEEDS  # noqa: E402
from dry_bean.paths import current_tree_rss_mb as _current_tree_rss_mb  # noqa: E402
from dry_bean.paths import sha256_file as _sha256_file  # noqa: E402


def _measure_single_sample_latency_ms(estimator: Pipeline, X_df: pd.DataFrame, n_samples: int = 100) -> float:
    k = min(n_samples, len(X_df))
    t0 = time.perf_counter()
    for i in range(k):
        estimator.predict(X_df.iloc[i : i + 1])
    return ((time.perf_counter() - t0) * 1000.0) / k


def _plot_confusion_matrix(cm: np.ndarray, labels: tuple[str, ...], out_path: Path) -> None:
    plt.figure(figsize=(8.5, 6.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, linewidths=0.4)
    plt.title("Nihai Model (StandardScaler + SVC RBF) — Test Seti Confusion Matrix (n = 2.709)")
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    started_utc = datetime.now(UTC).isoformat()
    peak_rss_mb = _current_tree_rss_mb()

    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    results_dir = PROJECT_ROOT / "reports" / "results" / "final_evaluation"
    figures_dir = PROJECT_ROOT / "reports" / "figures" / "final_model"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Veri dosyalarının SHA-256 parmak izleri (test verisi henüz okunmaz)
    data_files = [
        "Dry_Bean_Dataset.xlsx",
        "dry_bean_clean.csv",
        "X_train.csv",
        "y_train.csv",
        "X_test.csv",
        "y_test.csv",
    ]
    data_hashes = {fname: _sha256_file(data_dir / fname) for fname in data_files}

    # 2. Yalnızca X_train / y_train üzerinde 5-katlı Stratified CV ile hiperparametre seçimi
    X_train = pd.read_csv(data_dir / "X_train.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze()

    svm_grid = MODEL_SEARCH_GRIDS["SVM"]
    search_n_jobs = max(1, min((os.cpu_count() or 4) - 2, 8))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEEDS.outer_cv_seed)

    base_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf")),
    ])

    t_search = time.perf_counter()
    search = GridSearchCV(
        estimator=base_pipe,
        param_grid=svm_grid,
        scoring="f1_macro",
        cv=cv,
        refit=False,
        n_jobs=search_n_jobs,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    cv_search_sec = time.perf_counter() - t_search
    peak_rss_mb = max(peak_rss_mb, _current_tree_rss_mb())

    cv_results_df = pd.DataFrame(search.cv_results_)[
        ["param_model__C", "param_model__gamma", "mean_test_score", "std_test_score", "rank_test_score"]
    ].sort_values("rank_test_score")
    cv_results_df.to_csv(results_dir / "final_cv_grid_results.csv", index=False, encoding="utf-8-sig")

    selected_params = dict(search.best_params_)
    cv_best_macro_f1 = float(search.best_score_)
    cv_best_std = float(cv_results_df.iloc[0]["std_test_score"])

    # 3. Test setini açmadan ÖNCE model yapılandırmasını kilitle
    lock_payload = {
        "locked_utc": datetime.now(UTC).isoformat(),
        "locked_before_test_evaluation": True,
        "pipeline_steps": ["StandardScaler", "SVC(kernel='rbf')"],
        "selection_protocol": "5-fold StratifiedKFold on X_train ONLY (scoring='f1_macro')",
        "search_grid": svm_grid,
        "selected_params": selected_params,
        "train_cv_best_macro_f1_mean": cv_best_macro_f1,
        "train_cv_best_macro_f1_std": cv_best_std,
        "cv_search_time_sec": round(cv_search_sec, 4),
        "seeds": asdict(SEEDS),
        "data_sha256": data_hashes,
        "historical_test_exposure_disclosure": (
            "X_test.csv / y_test.csv önceki proje sürümünde (eski notebooklar) kullanılmıştır. "
            "Bu yeni protokolde test seti model seçimi ve hiperparametre ayarından tamamen izole tutulmuştur; "
            "ancak sonuçlar tamamen bağımsız dış doğrulama olarak değil, ana 5x5 Nested CV kanıtına ek "
            "tek seferlik kontrol olarak değerlendirilmelidir."
        ),
    }
    lock_path = models_dir / "final_svm_lock.json"
    lock_path.write_text(json.dumps(lock_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Model configuration LOCKED before test evaluation: {selected_params} (5-fold CV Macro F1={cv_best_macro_f1:.4f} ± {cv_best_std:.4f})", flush=True)

    # 4. Kilitli modeli X_train'in tamamıyla eğit ve kaydet
    final_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf")),
    ])
    final_model.set_params(**selected_params)

    t_fit = time.perf_counter()
    final_model.fit(X_train, y_train)
    fit_time_sec = time.perf_counter() - t_fit
    peak_rss_mb = max(peak_rss_mb, _current_tree_rss_mb())

    model_path = models_dir / "final_svm_rbf.joblib"
    joblib.dump(final_model, model_path)
    model_size_bytes = model_path.stat().st_size

    # 5. Tek seferlik nihai test değerlendirmesi (hiperparametre değişikliği kesinlikle yasak)
    X_test = pd.read_csv(data_dir / "X_test.csv")
    y_test = pd.read_csv(data_dir / "y_test.csv").squeeze()

    t_pred = time.perf_counter()
    y_pred = final_model.predict(X_test)
    batch_predict_sec = time.perf_counter() - t_pred
    single_sample_ms = _measure_single_sample_latency_ms(final_model, X_test, n_samples=100)
    peak_rss_mb = max(peak_rss_mb, _current_tree_rss_mb())

    cm = confusion_matrix(y_test, y_pred, labels=list(CLASS_LABELS))
    cm_df = pd.DataFrame(cm, index=list(CLASS_LABELS), columns=list(CLASS_LABELS))
    cm_df.to_csv(results_dir / "final_test_confusion_matrix.csv", encoding="utf-8-sig")
    _plot_confusion_matrix(cm, CLASS_LABELS, figures_dir / "final_svm_test_confusion_matrix.png")

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_test, y_pred, labels=list(CLASS_LABELS), zero_division=0
    )
    per_class_df = pd.DataFrame([
        {"class": cls, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for cls, p, r, f, s in zip(CLASS_LABELS, p_cls, r_cls, f1_cls, sup_cls, strict=True)
    ])
    per_class_df.to_csv(results_dir / "final_test_per_class.csv", index=False, encoding="utf-8-sig")

    y_t_arr = y_test.to_numpy()
    d_to_s = int(np.sum((y_t_arr == "DERMASON") & (y_pred == "SIRA")))
    s_to_d = int(np.sum((y_t_arr == "SIRA") & (y_pred == "DERMASON")))
    total_errors = int(np.sum(y_t_arr != y_pred))

    metrics = {
        "model": "StandardScaler + SVC (RBF)",
        "selected_C": selected_params["model__C"],
        "selected_gamma": selected_params["model__gamma"],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "dermason_to_sira_errors": d_to_s,
        "sira_to_dermason_errors": s_to_d,
        "dermason_sira_total_errors": d_to_s + s_to_d,
        "total_errors": total_errors,
        "dermason_sira_error_share_pct": round((d_to_s + s_to_d) / total_errors * 100.0, 2) if total_errors else 0.0,
        "fit_time_sec": round(fit_time_sec, 4),
        "batch_predict_time_sec": round(batch_predict_sec, 4),
        "single_sample_predict_time_ms": round(single_sample_ms, 4),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "model_file_size_bytes": int(model_size_bytes),
        "model_file_size_kb": round(model_size_bytes / 1024.0, 2),
    }

    pd.DataFrame([metrics]).to_csv(results_dir / "final_test_metrics.csv", index=False, encoding="utf-8-sig")
    (results_dir / "final_test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Model metadata dosyası
    pkgs = ["pandas", "numpy", "scikit-learn", "scipy", "joblib", "matplotlib", "seaborn", "psutil"]
    pkg_versions = {p: md.version(p) for p in pkgs}
    model_metadata = {
        "created_utc": datetime.now(UTC).isoformat(),
        "started_utc": started_utc,
        "model_artifact": "models/final_svm_rbf.joblib",
        "model_sha256": _sha256_file(model_path),
        "model_file_size_bytes": int(model_size_bytes),
        "lock_file": "models/final_svm_lock.json",
        "pipeline_steps": ["StandardScaler", "SVC(kernel='rbf')"],
        "selected_params": selected_params,
        "feature_names": list(X_train.columns),
        "class_labels": list(CLASS_LABELS),
        "n_support_vectors_total": int(final_model.named_steps["model"].n_support_.sum()),
        "train_cv_5fold_macro_f1": {"mean": cv_best_macro_f1, "std": cv_best_std},
        "final_test_metrics": metrics,
        "data_sha256": data_hashes,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_logical_cores": os.cpu_count(),
            "package_versions": pkg_versions,
        },
    }
    (models_dir / "final_svm_metadata.json").write_text(
        json.dumps(model_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"FINAL TEST DONE | Macro F1={metrics['macro_f1']:.4f} | Weighted F1={metrics['weighted_f1']:.4f} | "
        f"Acc={metrics['accuracy']:.4f} | BalAcc={metrics['balanced_accuracy']:.4f} | "
        f"Errors={total_errors} (D->S={d_to_s}, S->D={s_to_d}) | Model={metrics['model_file_size_kb']} KB",
        flush=True,
    )


if __name__ == "__main__":
    main()
