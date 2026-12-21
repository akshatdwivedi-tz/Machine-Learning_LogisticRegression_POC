"""Inference settings from a TOML file. No defaults: every key is required."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from aitc.training.config import ConfigError


@dataclass(frozen=True)
class InferenceConfig:
    low_confidence_threshold: float
    top_k: int
    cache_size: int


def load_inference_config(path: Path) -> InferenceConfig:
    """Load and validate. Raises ConfigError naming the missing key or bad value."""
    try:
        cfg = InferenceConfig(**tomllib.loads(path.read_text(encoding="utf-8")))
    except (TypeError, OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Invalid inference config {path}: {exc}") from exc
    if not 0 <= cfg.low_confidence_threshold <= 1:
        raise ConfigError("low_confidence_threshold must be between 0 and 1")
    if cfg.top_k < 1 or cfg.cache_size < 1:
        raise ConfigError("top_k and cache_size must be at least 1")
    return cfg
