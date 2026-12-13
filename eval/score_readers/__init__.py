"""Custom canvas/DOM and instrumented score extractors for local evaluation."""
from __future__ import annotations

from .base import REGISTRY, ScoreReader, ScoreReading, get_reader, register_reader

try:
    from .gga_readers import LOCAL_GGA_READERS, install_local_readers
except ImportError:  # pragma: no cover - when gga harness is not on PYTHONPATH
    LOCAL_GGA_READERS = {}

    def install_local_readers() -> list[str]:
        return []


__all__ = [
    "LOCAL_GGA_READERS",
    "REGISTRY",
    "ScoreReader",
    "ScoreReading",
    "get_reader",
    "install_local_readers",
    "register_reader",
]
