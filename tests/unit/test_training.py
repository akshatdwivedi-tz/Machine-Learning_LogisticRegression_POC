"""Tests for cleaning, splitting, config, the training pipeline and the model registry.

Training tests use SYNTHETIC tenants. They check that the pipeline behaves correctly,
not how good a model is on real tickets.
"""

import shutil
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from aitc.data.split import clean_target, split_three
from aitc.registry.store import load_current, withdraw_current
from aitc.synthetic.generator import TenantSpec, generate_tenant
from aitc.synthetic.vocab import TAXONOMY_A
from aitc.training.config import ConfigError, load_training_config
from aitc.training.gate import check_gate
from aitc.training.pipeline import train_tenant

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "training.toml"
CFG = load_training_config(CONFIG_PATH)


def _frame(spec: TenantSpec) -> pd.DataFrame:
    return pd.DataFrame([t.row for t in generate_tenant(spec)])


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> dict:
    models_dir = tmp_path_factory.mktemp("models")
    specs = {
        "t-clean": TenantSpec("t-clean", TAXONOMY_A, 1500, seed=11),
        "t-random": TenantSpec("t-random", TAXONOMY_A, 800, seed=13, random_labels=True),
        "t-small": TenantSpec("t-small", TAXONOMY_A, 60, seed=12),
    }
    results = {name: train_tenant(name, _frame(spec), CFG, models_dir) for name, spec in specs.items()}
    return {"dir": models_dir, "results": results}


def test_real_config_file_loads() -> None:
    assert CFG.train_share == 0.70 and CFG.gate.min_train_rows == 200


def test_config_missing_key_is_named(tmp_path: Path) -> None:
    broken = tmp_path / "t.toml"
    broken.write_text(CONFIG_PATH.read_text(encoding="utf-8").replace("seed = 42", ""), encoding="utf-8")
    with pytest.raises(ConfigError, match="seed"):
        load_training_config(broken)


def test_clean_target_removes_blank_conflicting_duplicate_and_rare() -> None:
    rows = [("a", "x", "A")] * 3 + [("b", "x", "A"), ("b", "x", "B"), ("c", "x", ""), ("d", "x", "A"), ("e", "x", "B")]
    df = pd.DataFrame(rows, columns=["title", "description", "category"])
    work, report = clean_target(df, "category", min_examples=2, policy="drop")
    assert report.blank_label == 1
    assert report.conflicts_dropped == 2  # both "b" rows, labels disagree
    assert report.duplicates_dropped == 2  # "a" appears three times
    assert report.rare_classes_dropped == {"B": 1}  # only "e" is left in class B
    assert set(work["category"]) == {"A"}


def test_split_has_no_text_in_more_than_one_part() -> None:
    work, _ = clean_target(_frame(TenantSpec("t", TAXONOMY_A, 1500, seed=11)), "category", 20, "drop")
    train, val, test, stratified = split_three(work, "category", 42, 0.70, 0.15)
    assert stratified
    assert not set(train["text"]) & set(val["text"])
    assert not set(train["text"]) & set(test["text"])
    assert not set(val["text"]) & set(test["text"])
    assert abs(len(train) / len(work) - 0.70) < 0.02 and abs(len(test) / len(work) - 0.15) < 0.02


def test_clean_synthetic_tenant_passes_every_target(trained: dict) -> None:
    for result in trained["results"]["t-clean"]:
        assert result.status == "passed", (result.target, result.reasons)
        assert result.metrics["macro_f1"] > result.metrics["baseline_macro_f1"] + 0.1


def test_random_label_tenant_never_passes(trained: dict) -> None:
    assert all(r.status != "passed" for r in trained["results"]["t-random"])


def test_tiny_tenant_never_passes(trained: dict) -> None:
    assert all(r.status in ("failed", "skipped") and r.reasons for r in trained["results"]["t-small"])


def test_only_passing_runs_have_a_current_model(trained: dict) -> None:
    models_dir = trained["dir"]
    assert load_current(models_dir, "t-clean", "category") is not None
    assert load_current(models_dir, "t-random", "category") is None
    assert load_current(models_dir, "t-small", "category") is None


def test_failed_run_keeps_reports_but_no_model_file(trained: dict) -> None:
    run_dir = next((trained["dir"] / "t-random" / "category").iterdir())
    assert (run_dir / "gate.json").is_file() and (run_dir / "metrics.json").is_file()
    assert not (run_dir / "model.joblib").exists()


def test_models_are_saved_per_tenant_and_not_shared(trained: dict) -> None:
    models_dir = trained["dir"]
    assert load_current(models_dir, "t-clean", "category") is not None
    assert load_current(models_dir, "no-such-tenant", "category") is None
    assert {p.name for p in models_dir.iterdir()} == {"t-clean", "t-random", "t-small"}


def test_loaded_model_predicts_only_its_own_labels(trained: dict) -> None:
    model, metadata = load_current(trained["dir"], "t-clean", "category") or (None, {})
    assert model is not None
    probs = model.predict_proba(["Charged twice for invoice ORD-12345 . Please refund the duplicate payment."])
    assert model.classes_[probs.argmax()] == "Billing"
    assert set(model.classes_) <= set(TAXONOMY_A.topics)
    assert metadata["is_synthetic"] is True


def test_retraining_creates_a_new_version_and_moves_current(trained: dict, tmp_path: Path) -> None:
    copy = tmp_path / "models"
    shutil.copytree(trained["dir"], copy)
    before = load_current(copy, "t-clean", "priority")[1]["version"]  # type: ignore[index]
    train_tenant("t-clean", _frame(TenantSpec("t-clean", TAXONOMY_A, 1500, seed=11)), CFG, copy)
    after = load_current(copy, "t-clean", "priority")[1]["version"]  # type: ignore[index]
    assert before != after
    assert len(list((copy / "t-clean" / "priority").glob("2*"))) == 2


def _metrics(**over: object) -> dict:
    """A metrics dict that passes every gate rule, with selected values overridden."""
    base = {"n_test": 200, "accuracy": 0.90, "baseline_accuracy": 0.40, "baseline_majority_class": "Medium",
            "macro_f1": 0.85, "baseline_macro_f1": 0.15, "weighted_f1": 0.90,
            "per_class": [{"class": "A", "support": 100, "recall": 0.9}, {"class": "B", "support": 100, "recall": 0.9}]}
    return {**base, **over}


def test_gate_passes_a_good_model() -> None:
    assert check_gate(CFG.gate, 1000, _metrics()).passed


def test_gate_rejects_a_model_worse_than_always_guessing_the_biggest_class() -> None:
    # Macro F1 and weighted F1 look fine, but accuracy 0.58 is below always answering the 77% class.
    result = check_gate(CFG.gate, 1000, _metrics(accuracy=0.58, baseline_accuracy=0.77))
    assert not result.passed and not result.checks["beats_baseline_accuracy"]
    assert any("always answering" in r for r in result.reasons)


def test_gate_rejects_macro_f1_under_the_absolute_floor() -> None:
    result = check_gate(CFG.gate, 1000, _metrics(macro_f1=0.45, baseline_macro_f1=0.05))
    assert not result.passed and not result.checks["min_macro_f1"]


def test_gate_skips_the_live_comparison_when_nothing_is_live() -> None:
    result = check_gate(CFG.gate, 1000, _metrics(), None)
    assert result.passed and "not_worse_than_live" not in result.checks


def test_gate_accepts_a_model_equal_or_slightly_below_the_live_one() -> None:
    assert check_gate(CFG.gate, 1000, _metrics(macro_f1=0.85), 0.85).passed
    assert check_gate(CFG.gate, 1000, _metrics(macro_f1=0.845), 0.85).passed  # inside the allowed drop of 0.01


def test_gate_rejects_a_model_clearly_worse_than_the_live_one() -> None:
    result = check_gate(CFG.gate, 1000, _metrics(macro_f1=0.80), 0.88)
    assert not result.passed and not result.checks["not_worse_than_live"]
    assert any("live model" in r for r in result.reasons)


def test_a_worse_retrain_is_not_promoted_and_the_live_model_keeps_serving(trained: dict, tmp_path: Path) -> None:
    copy = tmp_path / "models"
    shutil.copytree(trained["dir"], copy)
    live_before = load_current(copy, "t-clean", "category")[1]["version"]  # type: ignore[index]
    frame = _frame(TenantSpec("t-clean", TAXONOMY_A, 1500, seed=11))
    strict = replace(CFG, gate=replace(CFG.gate, max_macro_f1_drop_vs_live=-1.0))
    # A drop of -1.0 means "must be better than live by 1.0", which is impossible: stands in for a worse model.
    result = next(r for r in train_tenant("t-clean", frame, strict, copy) if r.target == "category")
    assert result.status == "failed" and any("live model" in reason for reason in result.reasons)
    assert load_current(copy, "t-clean", "category")[1]["version"] == live_before  # type: ignore[index]


def test_unknown_calibrate_target_is_rejected(tmp_path: Path) -> None:
    broken = tmp_path / "t.toml"
    broken.write_text(CONFIG_PATH.read_text(encoding="utf-8").replace('["priority"]', '["colour"]'), encoding="utf-8")
    with pytest.raises(ConfigError, match="colour"):
        load_training_config(broken)


def test_only_configured_targets_are_calibrated(trained: dict) -> None:
    priority, _ = load_current(trained["dir"], "t-clean", "priority")  # type: ignore[misc]
    category, _ = load_current(trained["dir"], "t-clean", "category")  # type: ignore[misc]
    assert type(priority).__name__ == "CalibratedClassifierCV"
    assert type(category).__name__ == "Pipeline"
    assert load_current(trained["dir"], "t-clean", "priority")[1]["calibrated"] is True  # type: ignore[index]


def test_calibrated_priority_is_not_under_confident(trained: dict) -> None:
    metrics = next(r for r in trained["results"]["t-clean"] if r.target == "priority").metrics
    at_half = next(row for row in metrics["at_confidence"] if row["threshold"] == 0.5)
    assert at_half["coverage"] > 0.5  # before calibration only about 1% of priority predictions reached 50%


def test_withdraw_current_stops_serving_but_keeps_versions(trained: dict, tmp_path: Path) -> None:
    copy = tmp_path / "models"
    shutil.copytree(trained["dir"], copy)
    assert withdraw_current(copy, "t-clean", "group") is True
    assert load_current(copy, "t-clean", "group") is None
    assert len(list((copy / "t-clean" / "group").glob("2*"))) >= 1  # the saved version is still there
    assert withdraw_current(copy, "t-clean", "group") is False  # nothing left to withdraw


def test_tampered_model_file_is_rejected(trained: dict, tmp_path: Path) -> None:
    copy = tmp_path / "models"
    shutil.copytree(trained["dir"], copy)
    metadata = load_current(copy, "t-clean", "group")[1]  # type: ignore[index]
    path = copy / "t-clean" / "group" / metadata["version"] / "model.joblib"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_current(copy, "t-clean", "group")
