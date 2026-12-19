"""Tam ölçekli 5x5 Nested Stratified CV ve Dermason-Sıra gruplanmış permutation importance çalıştırıcısı.

Yalnızca data/X_train.csv ve data/y_train.csv üzerinde çalışır; nihai test seti
(X_test.csv / y_test.csv) hiçbir aşamada okunmaz ve kullanılmaz.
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

# İç içe BLAS / OpenMP paralelliğini önle
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import psutil
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dry_bean.config import (  # noqa: E402
    CLASS_LABELS,
    GROUPED_PERM_CORR_THRESHOLD,
    MODEL_SEARCH_GRIDS,
    SEEDS,
    build_dummy_baselines,
    build_model_pipelines,
    count_grid_combinations,
)
from dry_bean.evaluation import run_nested_cv_benchmark  # noqa: E402
from dry_bean.grouped_importance import compute_grouped_permutation_importance_cv  # noqa: E402


def _collect_environment_metadata() -> dict:
    pkgs = ["pandas", "numpy", "scikit-learn", "scipy", "matplotlib", "seaborn", "openpyxl", "psutil"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = "not_installed"
    vm = psutil.virtual_memory()
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "total_ram_gb": round(vm.total / (1024**3), 2),
        "available_ram_start_gb": round(vm.available / (1024**3), 2),
        "package_versions": versions,
    }


def _plot_model_comparison(summary_df: pd.DataFrame, nested_sel_df: pd.DataFrame, out_path: Path) -> None:
    plot_df = summary_df.sort_values("macro_f1_mean", ascending=True).copy()
    nested_mean = float(nested_sel_df["macro_f1"].mean())

    plt.figure(figsize=(10, 5.5))
    colors = ["#9E9E9E" if "Dummy" in m else "#2E6F9E" for m in plot_df["model"]]
    plt.barh(plot_df["model"], plot_df["macro_f1_mean"], xerr=plot_df["macro_f1_std"], color=colors, capsize=4)
    plt.axvline(
        nested_mean,
        color="#D62728",
        linestyle="--",
        linewidth=1.5,
        label=f"İç CV Seçim Prosedürü Ort. Macro F1 = {nested_mean:.4f}",
    )
    for idx, row in enumerate(plot_df.itertuples()):
        plt.text(
            min(row.macro_f1_mean + row.macro_f1_std + 0.008, 0.995),
            idx,
            f"{row.macro_f1_mean:.4f} ± {row.macro_f1_std:.4f}",
            va="center",
            fontsize=8.5,
        )
    plt.xlim(0.0, 1.08)
    plt.xlabel("Dış CV Macro F1 (Ortalama ± Standart Sapma)")
    plt.title("5×5 Nested Stratified CV — Model Karşılaştırması (Yalnızca X_train)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_per_class_heatmap(per_class_df: pd.DataFrame, summary_df: pd.DataFrame, out_path: Path) -> None:
    model_order = summary_df["model"].tolist()
    pivot = per_class_df.pivot(index="model", columns="class", values="f1_mean").loc[
        model_order, list(CLASS_LABELS)
    ]
    plt.figure(figsize=(10, 5.5))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu", vmin=0.0, vmax=1.0, linewidths=0.4)
    plt.title("5×5 Nested CV — Sınıf Bazlı Ortalama F1-Skoru (Yalnızca X_train)")
    plt.xlabel("Fasulye Sınıfı")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_grouped_importance(summary_df: pd.DataFrame, out_path: Path) -> None:
    plot_df = summary_df.copy()
    labels = [
        f"{m[:48]}... ({n})" if len(m) > 48 else f"{m} ({n})"
        for m, n in zip(plot_df["members"], plot_df["n_features"], strict=True)
    ]
    plt.figure(figsize=(10, 5))
    plt.barh(labels, plot_df["mean_importance"], xerr=plot_df["std_across_folds"], color="#2E6F9E", capsize=4)
    plt.gca().invert_yaxis()
    plt.xlabel("Ortalama Macro F1 Düşüşü (± Fold SS)")
    plt.title("Dermason–Sıra Gruplanmış Permutation Importance (Spearman |ρ| ≥ 0.90, Yalnızca X_train CV)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    run_start = time.perf_counter()
    started_utc = datetime.now(UTC).isoformat()

    results_dir = PROJECT_ROOT / "reports" / "results" / "nested_cv_5x5"
    figures_dir = PROJECT_ROOT / "reports" / "figures" / "nested_cv_5x5"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Yalnızca eğitim verisini yükle (X_test / y_test kesinlikle okunmaz)
    X_train = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
    y_train = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv").squeeze()

    # İşlemci aşırı yüklenmesini önlemek için kontrollü paralellik (12 çekirdek -> 8 işçi, model içi n_jobs=1)
    search_n_jobs = max(1, min((os.cpu_count() or 4) - 2, 8))
    print(f"Starting 5x5 Nested Stratified CV on X_train {X_train.shape} (search_n_jobs={search_n_jobs}, estimator_n_jobs=1)", flush=True)

    t_nested_start = time.perf_counter()
    outputs = run_nested_cv_benchmark(
        X_train=X_train,
        y_train=y_train,
        model_pipelines=build_model_pipelines(seed=SEEDS.model_seed, n_jobs=1),
        param_grids=MODEL_SEARCH_GRIDS,
        dummy_pipelines=build_dummy_baselines(seed=SEEDS.dummy_seed),
        outer_splits=5,
        inner_splits=5,
        outer_seed=SEEDS.outer_cv_seed,
        inner_seed=SEEDS.inner_cv_seed,
        n_jobs=search_n_jobs,
        single_sample_trials=20,
        verbose=True,
    )
    nested_elapsed = time.perf_counter() - t_nested_start

    # CSV çıktılarını kaydet
    outputs["fold_results"].to_csv(results_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    outputs["summary"].to_csv(results_dir / "model_summary.csv", index=False, encoding="utf-8-sig")
    outputs["selected_hyperparameters"].to_csv(
        results_dir / "selected_hyperparameters.csv", index=False, encoding="utf-8-sig"
    )
    outputs["per_class_summary"].to_csv(results_dir / "per_class_summary.csv", index=False, encoding="utf-8-sig")
    outputs["oof_predictions"].to_csv(results_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    outputs["nested_model_selection"].to_csv(
        results_dir / "nested_model_selection.csv", index=False, encoding="utf-8-sig"
    )

    # Grafikleri üret
    _plot_model_comparison(
        outputs["summary"], outputs["nested_model_selection"], figures_dir / "model_comparison_macro_f1.png"
    )
    _plot_per_class_heatmap(
        outputs["per_class_summary"], outputs["summary"], figures_dir / "per_class_f1_heatmap.png"
    )

    # Dermason–Sıra Gruplanmış Permutation Importance (yalnızca X_train içinden)
    print("\nStarting Dermason-Sira Grouped Permutation Importance (5-fold CV, 10 repeats, X_train only)...", flush=True)
    t_gpi_start = time.perf_counter()
    mask_ds = y_train.isin(["DERMASON", "SIRA"])
    X_ds = X_train.loc[mask_ds].reset_index(drop=True)
    y_ds = (y_train.loc[mask_ds] == "SIRA").astype(int).reset_index(drop=True)

    ds_pipe = Pipeline([
        ("scaler", QuantileTransformer(output_distribution="normal", random_state=SEEDS.model_seed)),
        ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
    ])
    gpi_folds_df, gpi_summary_df = compute_grouped_permutation_importance_cv(
        pipeline=ds_pipe,
        X_dev=X_ds,
        y_dev=y_ds,
        n_splits=5,
        n_repeats=10,
        corr_threshold=GROUPED_PERM_CORR_THRESHOLD,
        cv_seed=SEEDS.grouped_perm_cv_seed,
        repeat_seed=SEEDS.grouped_perm_repeat_seed,
    )
    gpi_elapsed = time.perf_counter() - t_gpi_start

    gpi_folds_df.to_csv(
        results_dir / "dermason_sira_grouped_permutation_importance_folds.csv", index=False, encoding="utf-8-sig"
    )
    gpi_summary_df.to_csv(
        results_dir / "dermason_sira_grouped_permutation_importance_summary.csv", index=False, encoding="utf-8-sig"
    )
    _plot_grouped_importance(gpi_summary_df, figures_dir / "dermason_sira_grouped_permutation_importance.png")

    total_elapsed = time.perf_counter() - run_start
    nested_sel_df = outputs["nested_model_selection"]

    metadata = {
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "protocol": {
            "name": "5x5 Nested Stratified Cross-Validation",
            "outer_splits": 5,
            "inner_splits": 5,
            "primary_metric": "macro_f1",
            "dataset_used": "data/X_train.csv & data/y_train.csv ONLY (n=10834)",
            "held_out_test_used": False,
            "search_n_jobs": search_n_jobs,
            "estimator_n_jobs": 1,
        },
        "seeds": asdict(SEEDS),
        "hyperparameter_grids": {
            k: {pk: [str(v) if isinstance(v, tuple) else v for v in pv] for pk, pv in g.items()}
            for k, g in MODEL_SEARCH_GRIDS.items()
        },
        "grid_combination_counts": {k: count_grid_combinations(g) for k, g in MODEL_SEARCH_GRIDS.items()},
        "nested_model_selection_summary": {
            "macro_f1_mean": float(nested_sel_df["macro_f1"].mean()),
            "macro_f1_std": float(nested_sel_df["macro_f1"].std()),
            "weighted_f1_mean": float(nested_sel_df["weighted_f1"].mean()),
            "weighted_f1_std": float(nested_sel_df["weighted_f1"].std()),
            "accuracy_mean": float(nested_sel_df["accuracy"].mean()),
            "accuracy_std": float(nested_sel_df["accuracy"].std()),
            "balanced_accuracy_mean": float(nested_sel_df["balanced_accuracy"].mean()),
            "balanced_accuracy_std": float(nested_sel_df["balanced_accuracy"].std()),
            "selected_models_by_fold": nested_sel_df["selected_model"].tolist(),
        },
        "timing_sec": {
            "nested_cv_5x5_sec": round(nested_elapsed, 2),
            "grouped_perm_importance_sec": round(gpi_elapsed, 2),
            "total_wall_sec": round(total_elapsed, 2),
        },
        "memory": {
            "peak_tree_rss_mb": round(outputs["peak_rss_mb"], 2),
        },
        "warnings_count": len(outputs["warnings_log"]),
        "warnings_sample": outputs["warnings_log"][:25],
        "failures_count": len(outputs["failures_log"]),
        "failures": outputs["failures_log"],
        "environment": _collect_environment_metadata(),
    }
    (results_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nDONE! Nested CV: {nested_elapsed:.2f}s | Grouped PI: {gpi_elapsed:.2f}s | Total: {total_elapsed:.2f}s | Peak RSS: {outputs['peak_rss_mb']:.1f} MiB | Warnings: {len(outputs['warnings_log'])} | Failures: {len(outputs['failures_log'])}", flush=True)


if __name__ == "__main__":
    main()
