"""Training configuration loaded from a TOML file. No defaults: every key is required."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    """The training configuration is missing a key or has a bad value."""


@dataclass(frozen=True)
class GateConfig:
    min_train_rows: int
    min_test_rows: int
    min_macro_f1_over_baseline: float
    min_weighted_f1: float
    min_recall_for_large_classes: float
    large_class_support: int
    min_macro_f1: float  # absolute floor, whatever the baseline is
    min_accuracy_over_baseline: float  # accuracy must beat "always guess the biggest class" by this much
    max_macro_f1_drop_vs_live: float  # a new model may score at most this much below the live model on the same test rows


TARGET_NAMES = ("category", "priority", "group")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    train_share: float
    validation_share: float
    min_examples_per_class: int
    conflict_policy: str
    class_weight: str
    c_grid: tuple[float, ...]
    ngram_max: int
    min_df: int
    confidence_thresholds: tuple[float, ...]
    calibrate_targets: tuple[str, ...]  # targets whose final model gets calibrated probabilities
    gate: GateConfig


def load_training_config(path: Path) -> TrainingConfig:
    """Load and validate the training config. Raises ConfigError naming the problem."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        gate = GateConfig(**data.pop("gate"))
        data["c_grid"] = tuple(data["c_grid"])
        data["confidence_thresholds"] = tuple(data["confidence_thresholds"])
        data["calibrate_targets"] = tuple(data["calibrate_targets"])
        cfg = TrainingConfig(gate=gate, **data)
    except (KeyError, TypeError, OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Invalid training config {path}: {exc}") from exc
    if not 0 < cfg.train_share + cfg.validation_share < 1:
        raise ConfigError("train_share + validation_share must be between 0 and 1")
    if cfg.conflict_policy not in ("drop", "keep_first"):
        raise ConfigError(f"conflict_policy must be 'drop' or 'keep_first', got {cfg.conflict_policy!r}")
    unknown = [t for t in cfg.calibrate_targets if t not in TARGET_NAMES]
    if unknown:
        raise ConfigError(f"calibrate_targets has unknown target(s) {unknown}; allowed: {list(TARGET_NAMES)}")
    if cfg.class_weight not in ("balanced", "none"):
        raise ConfigError(f"class_weight must be 'balanced' or 'none', got {cfg.class_weight!r}")
    return cfg
