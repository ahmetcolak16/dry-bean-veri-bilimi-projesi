"""Proje dosya yolları, SHA-256 bütünlük ve süreç bellek ölçüm yardımcıları."""

from __future__ import annotations

import hashlib
from pathlib import Path

import psutil


def get_project_root(start: Path | None = None) -> Path:
    """Proje kök dizinini işaretçi dosya/klasörlerden (pyproject.toml, data/) çözer."""
    anchor = (start or Path(__file__)).resolve()
    candidates = [anchor, *anchor.parents]
    for candidate in candidates:
        if (candidate / "pyproject.toml").exists() or (
            (candidate / "data").is_dir() and (candidate / "src").is_dir()
        ):
            return candidate
    return Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    """Bir dosyanın SHA-256 özetini hesaplar."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_tree_rss_mb() -> float:
    """Mevcut süreç ve tüm alt işçilerinin toplam RSS bellek kullanımını (MiB) döndürür."""
    proc = psutil.Process()
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / (1024.0 * 1024.0)
