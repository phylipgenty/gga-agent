"""Custom canvas/DOM score extractors for local open-source browser game evaluation."""
from __future__ import annotations

from .base import ScoreReading, ScoreReader, REGISTRY, get_reader, register_reader

__all__ = ["ScoreReading", "ScoreReader", "REGISTRY", "get_reader", "register_reader"]
