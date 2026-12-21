"""Train, evaluate and gate the three models (category, priority, group) of ONE tenant.

Each target is independent: one can pass while another fails. Only data passed in
for this tenant is used, and artefacts are written only under this tenant's folder.
"""

from __future__ import annotations

import hashlib
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from aitc.data.split import TARGETS, CleanReport, clean_target, split_three
from aitc.registry.store import load_current, new_version, save_run
from aitc.training.config import TrainingConfig
from aitc.training.evaluate import evaluate
from aitc.training.gate import check_gate, insufficient_data_reasons
from aitc.training.models import build_final_model, tune_c


@dataclass
class TargetResult:
    tenant_id: str
    target: str
    status: str  # "passed", "failed" (trained or too little data) or "skipped" (fewer than 2 usable classes)
    reasons: list[str] = field(default_factory=list)
    clean: CleanReport | None = None
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    best_c: float | None = None
    c_scores: dict[float, float] = field(default_factory=dict)
    stratified: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)
    version: str | None = None


def _data_hash(work: pd.DataFrame, target: str) -> str:
    lines = sorted(f"{text}\t{label}" for text, label in zip(work["text"], work[target]))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _metadata(result: TargetResult, cfg: TrainingConfig, data_hash: str, is_synthetic: bool) -> dict[str, Any]:
    return {
        "tenant_id": result.tenant_id, "target": result.target, "version": result.version,
        "trained_at": datetime.now(timezone.utc).isoformat(), "algorithm": "tfidf_logreg",
        "is_synthetic": is_synthetic, "calibrated": result.target in cfg.calibrate_targets, "seed": cfg.seed, "config": asdict(cfg), "data_hash": data_hash,
        "clean": asdict(result.clean) if result.clean else None,
        "rows": {"train": result.n_train, "validation": result.n_val, "test": result.n_test},
        "stratified": result.stratified, "classes": result.classes, "best_c": result.best_c,
        "c_scores": {str(k): v for k, v in result.c_scores.items()},
        "library_versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                             "pandas": pd.__version__},
    }


def _finish(result: TargetResult, models_dir: Path, cfg: TrainingConfig, data_hash: str, is_synthetic: bool,
            passed: bool, checks: dict[str, bool], model: Pipeline | None,
            live_macro_f1: float | None = None) -> TargetResult:
    gate = {"passed": passed, "reasons": result.reasons, "checks": checks,
            "rules": asdict(cfg.gate), "live_macro_f1": live_macro_f1}
    save_run(models_dir, result.tenant_id, result.target, result.version or "", _metadata(result, cfg, data_hash, is_synthetic),
             result.metrics, gate, model if passed else None)
    return result


def _live_macro_f1(models_dir: Path, tenant_id: str, target: str, test: pd.DataFrame, y_fit: pd.Series,
                   cfg: TrainingConfig) -> float | None:
    """Macro F1 of the model that is live today, scored on the NEW test rows. None when nothing is live.

    The live model may have trained on rows that are now in the test set, which can only flatter it, so this
    comparison errs on the side of keeping the model that is already serving.
    """
    live = load_current(models_dir, tenant_id, target)
    if live is None:
        return None
    return float(evaluate(live[0], test, target, y_fit, cfg.confidence_thresholds)["macro_f1"])


def train_target(tenant_id: str, df: pd.DataFrame, target: str, cfg: TrainingConfig, models_dir: Path) -> TargetResult:
    """Run the whole recipe for one tenant and one target."""
    work, clean = clean_target(df, target, cfg.min_examples_per_class, cfg.conflict_policy)
    result = TargetResult(tenant_id, target, "skipped", clean=clean)
    data_hash = _data_hash(work, target)
    result.version = new_version(data_hash)
    is_synthetic = "is_synthetic" in df.columns and bool((df["is_synthetic"] == "true").all())
    result.classes = sorted(work[target].unique())

    if len(result.classes) < 2:
        result.reasons = [f"fewer than 2 classes with at least {cfg.min_examples_per_class} examples after cleaning"]
        return _finish(result, models_dir, cfg, data_hash, is_synthetic, False, {}, None)

    fit_estimate = int(len(work) * (cfg.train_share + cfg.validation_share))
    early = insufficient_data_reasons(cfg.gate, fit_estimate, len(work) - fit_estimate)
    if early:
        result.status, result.reasons = "failed", early
        return _finish(result, models_dir, cfg, data_hash, is_synthetic, False, {"enough_rows": False}, None)

    train, val, test, result.stratified = split_three(work, target, cfg.seed, cfg.train_share, cfg.validation_share)
    result.n_train, result.n_val, result.n_test = len(train), len(val), len(test)
    result.best_c, result.c_scores = tune_c(cfg, train, val, target)
    fit = pd.concat([train, val])
    model = build_final_model(cfg, result.best_c, target).fit(fit["text"], fit[target])
    result.metrics = evaluate(model, test, target, fit[target], cfg.confidence_thresholds)
    live_macro_f1 = _live_macro_f1(models_dir, tenant_id, target, test, fit[target], cfg)
    verdict = check_gate(cfg.gate, len(fit), result.metrics, live_macro_f1)
    result.status = "passed" if verdict.passed else "failed"
    result.reasons = verdict.reasons
    return _finish(result, models_dir, cfg, data_hash, is_synthetic, verdict.passed, verdict.checks, model,
                   live_macro_f1)


def train_tenant(tenant_id: str, df: pd.DataFrame, cfg: TrainingConfig, models_dir: Path) -> list[TargetResult]:
    """Train category, priority and group for one tenant from that tenant's data only."""
    return [train_target(tenant_id, df, target, cfg, models_dir) for target in TARGETS]
