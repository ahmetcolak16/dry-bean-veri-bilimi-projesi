"""Ham Dry Bean veri setinden temizlenmiş, bölünmüş ve ölçeklenmiş CSV'leri otomatik üreten modül."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import GLOBAL_SEED
from .paths import get_project_root

REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = (
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
)
TARGET_COLUMN: str = "Class"


def prepare_dry_bean_data(
    raw_excel_path: Path,
    output_dir: Path,
    test_size: float = 0.2,
    random_state: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Ham Excel dosyasından temiz, bölünmüş ve sızıntısız ölçeklenmiş CSV dosyalarını üretir.

    Adımlar:
    1. Ham veri okunur ve sütun şeması doğrulanır.
    2. Birebir tekrarlı satırlar (68 HOROZ kaydı) bölünme öncesinde kaldırılır.
    3. Stratified %80/%20 eğitim-test bölünmesi yapılır; kesişimsizlik doğrulanır.
    4. StandardScaler yalnızca X_train üzerinde fit edilip X_test'e uygulanır.
    """
    if not raw_excel_path.exists():
        raise FileNotFoundError(f"Ham veri seti bulunamadı: {raw_excel_path}")

    df = pd.read_excel(raw_excel_path)
    expected_cols = [*REQUIRED_FEATURE_COLUMNS, TARGET_COLUMN]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Ham veri setinde eksik sütunlar var: {missing}")

    n_raw = len(df)
    n_missing = int(df.isna().sum().sum())
    if n_missing > 0:
        raise ValueError(f"Ham veri setinde beklenmeyen {n_missing} eksik değer bulundu.")

    df_clean = df.drop_duplicates().reset_index(drop=True)
    n_duplicates_removed = n_raw - len(df_clean)

    X = df_clean[list(REQUIRED_FEATURE_COLUMNS)]
    y = df_clean[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    overlap = set(map(tuple, X_train.to_numpy())) & set(map(tuple, X_test.to_numpy()))
    if overlap:
        raise RuntimeError(f"Eğitim ve test kümeleri arasında {len(overlap)} çakışan satır tespit edildi!")

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns, index=X_test.index
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_dir / "dry_bean_clean.csv", index=False, encoding="utf-8-sig")
    X_train.to_csv(output_dir / "X_train.csv", index=False, encoding="utf-8-sig")
    X_test.to_csv(output_dir / "X_test.csv", index=False, encoding="utf-8-sig")
    y_train.to_csv(output_dir / "y_train.csv", index=False, encoding="utf-8-sig")
    y_test.to_csv(output_dir / "y_test.csv", index=False, encoding="utf-8-sig")
    X_train_scaled.to_csv(output_dir / "X_train_scaled.csv", index=False, encoding="utf-8-sig")
    X_test_scaled.to_csv(output_dir / "X_test_scaled.csv", index=False, encoding="utf-8-sig")

    return {
        "n_raw": n_raw,
        "n_clean": len(df_clean),
        "n_duplicates_removed": n_duplicates_removed,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "output_dir": str(output_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    """Veri hazırlama CLI argüman ayrıştırıcısını oluşturur."""
    root = get_project_root()
    parser = argparse.ArgumentParser(
        prog="dry-bean-prepare-data",
        description="Ham Dry_Bean_Dataset.xlsx dosyasından temizlenmiş ve bölünmüş CSV dosyalarını üretir.",
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=root / "data" / "Dry_Bean_Dataset.xlsx",
        help="Ham Excel veri setinin yolu.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "data",
        help="Üretilen CSV dosyalarının yazılacağı klasör.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=GLOBAL_SEED,
        help="Stratified eğitim/test bölünmesi için rastgelelik tohumu.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası."""
    args = build_parser().parse_args(argv)
    summary = prepare_dry_bean_data(
        raw_excel_path=args.raw_path,
        output_dir=args.output_dir,
        random_state=args.random_state,
    )
    print(
        f"Veri hazırlama tamamlandı: ham={summary['n_raw']}, temiz={summary['n_clean']} "
        f"(-{summary['n_duplicates_removed']} tekrar), train={summary['n_train']}, test={summary['n_test']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
