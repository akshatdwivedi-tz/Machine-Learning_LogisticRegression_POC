"""Deployment gate: a model is only made available if every rule passes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aitc.training.config import GateConfig


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: list[str]  # why it failed (empty when it passed)
    checks: dict[str, bool]


def insufficient_data_reasons(gate: GateConfig, n_fit_rows: int, n_test_rows: int) -> list[str]:
    """Row-count rules. Also used to stop early before training when data is clearly too small."""
    reasons = []
    if n_fit_rows < gate.min_train_rows:
        reasons.append(f"only {n_fit_rows} rows to train on, need at least {gate.min_train_rows}")
    if n_test_rows < gate.min_test_rows:
        reasons.append(f"only {n_test_rows} test rows, need at least {gate.min_test_rows}")
    return reasons


def check_gate(gate: GateConfig, n_fit_rows: int, metrics: dict[str, Any],
               live_macro_f1: float | None = None) -> GateResult:
    """Apply every rule to a trained model's test metrics.

    `live_macro_f1` is the macro F1 that the model live today scores on the SAME test rows (None when no model
    is live). A retrained model may not be worse than it by more than `max_macro_f1_drop_vs_live`.
    """
    reasons = insufficient_data_reasons(gate, n_fit_rows, metrics["n_test"])
    checks = {"enough_rows": not reasons}
    gain = metrics["macro_f1"] - metrics["baseline_macro_f1"]
    checks["beats_baseline"] = gain >= gate.min_macro_f1_over_baseline
    if not checks["beats_baseline"]:
        reasons.append(f"macro F1 {metrics['macro_f1']:.2f} beats the majority baseline "
                       f"{metrics['baseline_macro_f1']:.2f} by only {gain:.2f}, need {gate.min_macro_f1_over_baseline:.2f}")
    checks["weighted_f1"] = metrics["weighted_f1"] >= gate.min_weighted_f1
    if not checks["weighted_f1"]:
        reasons.append(f"weighted F1 {metrics['weighted_f1']:.2f} is below {gate.min_weighted_f1:.2f}")
    acc_gain = metrics["accuracy"] - metrics["baseline_accuracy"]
    checks["beats_baseline_accuracy"] = acc_gain >= gate.min_accuracy_over_baseline
    if not checks["beats_baseline_accuracy"]:
        reasons.append(f"accuracy {metrics['accuracy']:.2f} does not beat always answering "
                       f"'{metrics['baseline_majority_class']}' ({metrics['baseline_accuracy']:.2f}) "
                       f"by {gate.min_accuracy_over_baseline:.2f}")
    checks["min_macro_f1"] = metrics["macro_f1"] >= gate.min_macro_f1
    if not checks["min_macro_f1"]:
        reasons.append(f"macro F1 {metrics['macro_f1']:.2f} is below the absolute floor {gate.min_macro_f1:.2f}")
    weak = [c["class"] for c in metrics["per_class"]
            if c["support"] > gate.large_class_support and c["recall"] < gate.min_recall_for_large_classes]
    checks["no_ignored_class"] = not weak
    if weak:
        reasons.append(f"classes with recall below {gate.min_recall_for_large_classes:.2f}: {weak}")
    if live_macro_f1 is not None:
        checks["not_worse_than_live"] = metrics["macro_f1"] >= live_macro_f1 - gate.max_macro_f1_drop_vs_live
        if not checks["not_worse_than_live"]:
            reasons.append(f"macro F1 {metrics['macro_f1']:.2f} is worse than the live model's {live_macro_f1:.2f} "
                           f"on the same test rows (allowed drop {gate.max_macro_f1_drop_vs_live:.2f})")
    return GateResult(all(checks.values()), reasons, checks)
