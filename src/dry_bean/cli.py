"""Kaydedilmiş nihai SVM (RBF) modeliyle tek örnek ve toplu CSV tahmini yapan CLI.

GÜVENLİK UYARISI:
    Joblib dosyaları (pickle tabanlı serileştirme) rastgele Python kodu çalıştırabilir.
    --model-path ile yalnızca güvendiğiniz, SHA-256 doğrulaması yapılmış model
    dosyalarını yükleyiniz; üçüncü taraf veya doğrulanmamış .joblib dosyalarını
    kesinlikle yüklemeyiniz.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data_prep import REQUIRED_FEATURE_COLUMNS
from .paths import get_project_root

STRICTLY_POSITIVE_COLUMNS: tuple[str, ...] = (
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "ConvexArea",
    "EquivDiameter",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
)
UNIT_INTERVAL_COLUMNS: tuple[str, ...] = (
    "Eccentricity",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
)


def validate_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Girdi DataFrame'inin 16 morfolojik sütunu, türleri ve geçerli aralıkları açısından doğrular."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Girdi verisi bir pandas.DataFrame olmalıdır.")
    if df.empty:
        raise ValueError("Girdi verisi boş (0 satır). Tahmin için en az 1 örnek gereklidir.")

    expected = list(REQUIRED_FEATURE_COLUMNS)
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Eksik zorunlu özellik sütunları: {missing}")

    extra = [col for col in df.columns if col not in expected]
    if extra:
        raise ValueError(
            f"Beklenmeyen ekstra sütunlar tespit edildi: {extra}. "
            f"Yalnızca 16 morfolojik özellik sütunu verilmelidir."
        )

    validated = df[expected].copy()

    # Sayısal tür dönüşümü ve geçersiz değer (metin / NaN / Inf) kontrolü
    for col in expected:
        coerced = pd.to_numeric(validated[col], errors="coerce")
        bad_mask = coerced.isna()
        if bad_mask.any():
            bad_rows = validated.index[bad_mask].tolist()[:5]
            raise ValueError(
                f"'{col}' sütununda eksik veya sayısal olmayan değer(ler) var (ör. satırlar: {bad_rows})."
            )
        if not np.isfinite(coerced.to_numpy(dtype=float)).all():
            raise ValueError(f"'{col}' sütununda sonsuz (Inf / -Inf) değer tespit edildi.")
        validated[col] = coerced.astype(float)

    for col in STRICTLY_POSITIVE_COLUMNS:
        if (validated[col] <= 0.0).any():
            raise ValueError(f"'{col}' sütunu fiziksel olarak kesin pozitif (> 0) olmalıdır.")

    for col in UNIT_INTERVAL_COLUMNS:
        if ((validated[col] < 0.0) | (validated[col] > 1.0)).any():
            raise ValueError(f"'{col}' sütunu [0, 1] aralığında olmalıdır.")

    return validated


def load_trusted_model(model_path: Path) -> Any:
    """Güvenilir kaynaktan kaydedilmiş joblib modelini yükler."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {model_path}. "
            "Önce nihai modelin eğitilip kaydedildiğini doğrulayın."
        )
    if model_path.suffix.lower() != ".joblib":
        raise ValueError(f"Desteklenmeyen model uzantısı '{model_path.suffix}'. '.joblib' bekleniyor.")
    return joblib.load(model_path)


def predict_dataframe(model: Any, df: pd.DataFrame) -> pd.DataFrame:
    """Doğrulanmış DataFrame üzerinde sınıf tahmini ve karar marjı üretir."""
    validated = validate_feature_dataframe(df)
    preds = model.predict(validated)

    out = validated.copy()
    out["predicted_class"] = preds

    if hasattr(model, "decision_function"):
        scores = model.decision_function(validated)
        if scores.ndim == 2 and scores.shape[1] >= 2:
            sorted_s = np.sort(scores, axis=1)
            out["decision_margin"] = sorted_s[:, -1] - sorted_s[:, -2]
    return out


def _parse_single_sample(single_json: str | None, single_features: str | None) -> pd.DataFrame:
    if single_json is not None:
        try:
            payload = json.loads(single_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Geçersiz JSON girdisi: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("--single-json bir JSON nesnesi (özellik_adı: değer sözlüğü) olmalıdır.")
        return pd.DataFrame([payload])

    assert single_features is not None
    parts = [p.strip() for p in single_features.split(",") if p.strip() != ""]
    if len(parts) != len(REQUIRED_FEATURE_COLUMNS):
        raise ValueError(
            f"--single-features tam olarak {len(REQUIRED_FEATURE_COLUMNS)} virgülle ayrılmış "
            f"sayısal değer içermelidir; verilen: {len(parts)}."
        )
    return pd.DataFrame([dict(zip(REQUIRED_FEATURE_COLUMNS, parts, strict=True))])


def build_parser() -> argparse.ArgumentParser:
    """Tahmin CLI argüman ayrıştırıcısını oluşturur."""
    root = get_project_root()
    parser = argparse.ArgumentParser(
        prog="dry-bean-predict",
        description=(
            "Kaydedilmiş nihai SVM (RBF) modeliyle tek örnek veya CSV toplu tahmini yapar. "
            "GÜVENLİK: --model-path için yalnızca güvenilir kaynaklı .joblib dosyası kullanın."
        ),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=root / "models" / "final_svm_rbf.joblib",
        help="Güvenilir .joblib model dosyasının yolu.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input-csv", type=Path, help="16 morfolojik özellik içeren girdi CSV yolu.")
    mode.add_argument("--single-json", type=str, help="Tek örnek için 16 özelliği içeren JSON sözlüğü.")
    mode.add_argument(
        "--single-features",
        type=str,
        help="Tek örnek için standart sütun sırasında virgülle ayrılmış 16 sayısal değer.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Toplu CSV modunda tahminlerin kaydedileceği dosya yolu.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Tahmin CLI giriş noktası."""
    args = build_parser().parse_args(argv)
    try:
        model = load_trusted_model(args.model_path)
        if args.input_csv is not None:
            if not args.input_csv.exists():
                raise FileNotFoundError(f"Girdi CSV dosyası bulunamadı: {args.input_csv}")
            raw_df = pd.read_csv(args.input_csv)
            result_df = predict_dataframe(model, raw_df)
            if args.output_csv is not None:
                args.output_csv.parent.mkdir(parents=True, exist_ok=True)
                result_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
                print(f"Tahminler kaydedildi ({len(result_df)} satır): {args.output_csv}")
            else:
                cols = [c for c in ("predicted_class", "decision_margin") if c in result_df.columns]
                print(result_df[cols].to_string(index=True))
        else:
            sample_df = _parse_single_sample(args.single_json, args.single_features)
            result_df = predict_dataframe(model, sample_df)
            row = result_df.iloc[0]
            out_payload = {"predicted_class": str(row["predicted_class"])}
            if "decision_margin" in result_df.columns:
                out_payload["decision_margin"] = round(float(row["decision_margin"]), 6)
            print(json.dumps(out_payload, ensure_ascii=False))
        return 0
    except (ValueError, FileNotFoundError, pd.errors.EmptyDataError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
