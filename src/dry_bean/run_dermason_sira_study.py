"""Dermason–Sıra yeniden geliştirilen deneylerinin (ikili ve 7 sınıflı) çalıştırıcısı.

Yalnızca data/X_train.csv ve data/y_train.csv üzerinde çalışır; nihai test setine dokunmaz.
Çıktılar reports/results/dermason_sira_study/ ve reports/figures/dermason_sira_study/
klasörlerine yazılır (ana 5x5 Nested CV sonuçlarının üzerine yazmaz).
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dry_bean.config import CLASS_LABELS  # noqa: E402
from dry_bean.dermason_sira import (  # noqa: E402
    DERMASON_LABEL,
    MULTISEED_LIST,
    SIRA_LABEL,
    evaluate_dermason_sira_methods_multiseed,
)


def _verify_multiclass_svc_decision_alignment(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Çok sınıflı SVC (ovr) decision_function argmax değerinin predict() ile %100 örtüştüğünü doğrular."""
    pipe = Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf", C=10.0, gamma="scale"))])
    X_s, y_s = X_train.iloc[:1500], y_train.iloc[:1500]
    pipe.fit(X_s, y_s)
    pred = pipe.predict(X_s)
    scores = pipe.decision_function(X_s)
    argmax_pred = pipe.classes_[np.argmax(scores, axis=1)]
    match_ratio = float(np.mean(pred == argmax_pred))
    assert match_ratio == 1.0, f"SVC decision_function argmax predict ile örtüşmüyor: {match_ratio}"
    return {"svc_ovr_argmax_predict_match_ratio": match_ratio, "decision_function_shape": "ovr"}


def _plot_delta_comparison(summary_df: pd.DataFrame, title: str, out_path: Path) -> None:
    df = summary_df[summary_df["method"] != "Baseline (SVC RBF)"].copy()
    plt.figure(figsize=(9.5, 4.8))
    colors = ["#2E8B57" if v > 0 else "#C94C4C" for v in df["delta_macro_f1_mean"]]
    plt.barh(df["method"], df["delta_macro_f1_mean"], xerr=df["delta_macro_f1_std"], color=colors, capsize=4)
    plt.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    plt.xlabel("Baseline'a Göre Ortalama Macro F1 Farkı (Δ ± SS)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_multiseed_stability(seed_means_df: pd.DataFrame, title: str, out_path: Path) -> None:
    df = seed_means_df[seed_means_df["method"] != "Baseline (SVC RBF)"].copy()
    plt.figure(figsize=(9.5, 5.0))
    for method, grp in df.groupby("method"):
        grp_s = grp.sort_values("seed")
        plt.plot(grp_s["seed"].astype(str), grp_s["delta_macro_f1_vs_baseline"], marker="o", linewidth=1.8, label=method)
    plt.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    plt.xlabel("Rastgelelik Tohumu (Seed)")
    plt.ylabel("Tohum Ortalaması Macro F1 Farkı (Δ)")
    plt.title(title)
    plt.legend(loc="best", fontsize=8.5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_confusion_matrices(
    agg_cms: dict[str, np.ndarray],
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    methods = list(agg_cms.keys())
    n = len(methods)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, method in zip(axes_flat, methods, strict=False):
        cm = agg_cms[method]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
        ax.set_title(method, fontsize=9.5)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.tick_params(axis="x", rotation=40, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)
    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def _plot_selective_risk(sel_df: pd.DataFrame, title: str, out_path: Path) -> None:
    if sel_df.empty:
        return
    plt.figure(figsize=(8.5, 4.8))
    plt.plot(sel_df["coverage_mean"], sel_df["selective_risk_mean"], marker="o", linewidth=2)
    for row in sel_df.itertuples():
        plt.annotate(
            f"τ={row.margin_threshold:.2f}",
            (row.coverage_mean, row.selective_risk_mean),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )
    plt.xlabel("Kapsam (Coverage)")
    plt.ylabel("Seçici Risk (Selective Risk = 1 - Covered Accuracy)")
    plt.title(title)
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    t0 = time.perf_counter()
    started_utc = datetime.now(UTC).isoformat()
    results_dir = PROJECT_ROOT / "reports" / "results" / "dermason_sira_study"
    figures_dir = PROJECT_ROOT / "reports" / "figures" / "dermason_sira_study"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_train = pd.read_csv(PROJECT_ROOT / "data" / "X_train.csv")
    y_train = pd.read_csv(PROJECT_ROOT / "data" / "y_train.csv").squeeze()

    precheck = _verify_multiclass_svc_decision_alignment(X_train, y_train)
    print(f"Pre-check OK: {precheck}", flush=True)

    search_n_jobs = max(1, min((os.cpu_count() or 4) - 2, 8))

    # 1. İkili Dermason–Sıra çalışması (n = 4.946, yalnızca X_train içinden)
    print(f"Starting Binary Dermason-Sira 5x5 multiseed study (seeds={MULTISEED_LIST}, n_jobs={search_n_jobs})...", flush=True)
    mask_ds = y_train.isin([DERMASON_LABEL, SIRA_LABEL])
    X_ds = X_train.loc[mask_ds].reset_index(drop=True)
    y_ds = (y_train.loc[mask_ds] == SIRA_LABEL).astype(int).reset_index(drop=True)

    t_bin = time.perf_counter()
    bin_out = evaluate_dermason_sira_methods_multiseed(
        X_ds, y_ds, task_mode="binary", seeds=MULTISEED_LIST, n_outer_splits=5, n_inner_splits=3, n_jobs=search_n_jobs
    )
    bin_sec = time.perf_counter() - t_bin
    print(f"Binary study finished in {bin_sec:.2f}s (peak RSS={bin_out['peak_rss_mb']:.1f} MiB)", flush=True)

    bin_out["fold_results"].to_csv(results_dir / "binary_methods_folds.csv", index=False, encoding="utf-8-sig")
    bin_out["seed_means"].to_csv(results_dir / "binary_seed_means.csv", index=False, encoding="utf-8-sig")
    bin_out["summary"].to_csv(results_dir / "binary_methods_summary.csv", index=False, encoding="utf-8-sig")
    bin_out["selective_prediction"].to_csv(
        results_dir / "binary_selective_prediction.csv", index=False, encoding="utf-8-sig"
    )
    _plot_delta_comparison(
        bin_out["summary"],
        "İkili Dermason–Sıra (5 Tohum × 5 Fold) — Baseline'a Göre Macro F1 Farkı",
        figures_dir / "binary_methods_delta.png",
    )
    _plot_multiseed_stability(
        bin_out["seed_means"],
        "İkili Dermason–Sıra — Çoklu Tohum Kararlılık Analizi",
        figures_dir / "binary_multiseed_stability.png",
    )
    _plot_confusion_matrices(
        bin_out["confusion_matrices"],
        ["DERMASON", "SIRA"],
        "İkili Dermason–Sıra — Toplam OOF Confusion Matrix (25 Fold Toplamı)",
        figures_dir / "binary_confusion_matrices.png",
    )
    _plot_selective_risk(
        bin_out["selective_prediction"],
        "İkili Dermason–Sıra — Kapsam vs Seçici Risk (Abstention)",
        figures_dir / "binary_selective_risk.png",
    )

    # 2. Yedi sınıflı genel etki çalışması (n = 10.834, yalnızca X_train)
    print(f"Starting 7-Class Multiclass 5x5 multiseed study (seeds={MULTISEED_LIST}, n_jobs={search_n_jobs})...", flush=True)
    t_mc = time.perf_counter()
    mc_out = evaluate_dermason_sira_methods_multiseed(
        X_train, y_train, task_mode="multiclass", seeds=MULTISEED_LIST, n_outer_splits=5, n_inner_splits=3, n_jobs=search_n_jobs
    )
    mc_sec = time.perf_counter() - t_mc
    print(f"Multiclass study finished in {mc_sec:.2f}s (peak RSS={mc_out['peak_rss_mb']:.1f} MiB)", flush=True)

    mc_out["fold_results"].to_csv(results_dir / "multiclass_methods_folds.csv", index=False, encoding="utf-8-sig")
    mc_out["seed_means"].to_csv(results_dir / "multiclass_seed_means.csv", index=False, encoding="utf-8-sig")
    mc_out["summary"].to_csv(results_dir / "multiclass_methods_summary.csv", index=False, encoding="utf-8-sig")
    mc_out["selective_prediction"].to_csv(
        results_dir / "multiclass_selective_prediction.csv", index=False, encoding="utf-8-sig"
    )
    _plot_delta_comparison(
        mc_out["summary"],
        "7 Sınıflı Genel Model (5 Tohum × 5 Fold) — Baseline'a Göre Macro F1 Farkı",
        figures_dir / "multiclass_methods_delta.png",
    )
    _plot_multiseed_stability(
        mc_out["seed_means"],
        "7 Sınıflı Genel Model — Çoklu Tohum Kararlılık Analizi",
        figures_dir / "multiclass_multiseed_stability.png",
    )
    _plot_confusion_matrices(
        mc_out["confusion_matrices"],
        list(CLASS_LABELS),
        "7 Sınıflı Genel Model — Toplam OOF Confusion Matrix (25 Fold Toplamı)",
        figures_dir / "multiclass_confusion_matrices.png",
    )
    _plot_selective_risk(
        mc_out["selective_prediction"],
        "7 Sınıflı Genel Model — Kapsam vs Seçici Risk (Abstention)",
        figures_dir / "multiclass_selective_risk.png",
    )

    peak_rss = max(float(bin_out["peak_rss_mb"]), float(mc_out["peak_rss_mb"]))
    meta = {
        "started_utc": started_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "held_out_test_used": False,
        "prechecks": precheck,
        "seeds": list(MULTISEED_LIST),
        "outer_splits_per_seed": 5,
        "inner_splits": 3,
        "search_n_jobs": search_n_jobs,
        "peak_tree_rss_mb": round(peak_rss, 2),
        "timing_sec": {
            "binary_study_sec": round(bin_sec, 2),
            "multiclass_study_sec": round(mc_sec, 2),
            "total_sec": round(time.perf_counter() - t0, 2),
        },
    }
    (results_dir / "study_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DONE! binary={bin_sec:.2f}s | multiclass={mc_sec:.2f}s | total={meta['timing_sec']['total_sec']}s | peak_rss={peak_rss:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
