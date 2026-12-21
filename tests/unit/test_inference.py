"""Tests for the tenant-scoped inference service (models trained on SYNTHETIC tenants)."""

from pathlib import Path

import pandas as pd
import pytest

from aitc.data.split import clean_target
from aitc.data.text import ticket_text
from aitc.inference import service as service_module
from aitc.inference.config import InferenceConfig, load_inference_config
from aitc.inference.service import InferenceService, UnknownTenantError
from aitc.synthetic.generator import TenantSpec, generate_tenant
from aitc.synthetic.vocab import TAXONOMY_A, TAXONOMY_B
from aitc.training.config import ConfigError, load_training_config
from aitc.training.pipeline import train_tenant

ROOT = Path(__file__).resolve().parents[2]
CFG = load_training_config(ROOT / "config" / "training.toml")
INF = InferenceConfig(low_confidence_threshold=0.5, top_k=3, cache_size=8)
BILLING = "Charged twice for invoice ORD-20001"
BILLING_BODY = "Please refund the duplicate payment. This is urgent for us."


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("models")
    for spec in (
        TenantSpec("tenant-a", TAXONOMY_A, 1200, seed=11),
        TenantSpec("tenant-b", TAXONOMY_B, 800, seed=15),
        TenantSpec("tenant-rand", TAXONOMY_A, 800, seed=13, random_labels=True),
    ):
        train_tenant(spec.name, pd.DataFrame([t.row for t in generate_tenant(spec)]), CFG, directory)
    return directory


def test_ticket_text_matches_the_text_used_in_training() -> None:
    df = pd.DataFrame([{"title": " Hi ", "description": " there ", "category": "A"}])
    work, _ = clean_target(df, "category", 1, "drop")
    assert work["text"].iloc[0] == ticket_text(" Hi ", " there ")


def test_inference_config_loads_and_missing_key_is_named(tmp_path: Path) -> None:
    assert load_inference_config(ROOT / "config" / "inference.toml").top_k == 3
    bad = tmp_path / "i.toml"
    bad.write_text("top_k = 3\ncache_size = 4\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="low_confidence_threshold"):
        load_inference_config(bad)


def test_prediction_has_all_targets_confidence_and_version(models_dir: Path) -> None:
    result = InferenceService(models_dir, INF).predict("tenant-a", BILLING, BILLING_BODY)
    assert result.is_synthetic is True
    assert set(result.predictions) == {"category", "priority", "group"}
    category = result.predictions["category"]
    assert category.label == "Billing" and category.status == "ok" and category.model_version
    assert len(category.top_k) == 3 and sum(p["score"] for p in category.top_k) <= 1.0001
    assert category.top_k[0]["score"] == category.confidence


def test_each_tenant_only_ever_returns_its_own_labels(models_dir: Path) -> None:
    service = InferenceService(models_dir, INF)
    a = service.predict("tenant-a", BILLING, BILLING_BODY)
    b = service.predict("tenant-b", "Laptop will not boot", "The screen stays black.")
    assert a.predictions["category"].label in TAXONOMY_A.topics
    assert b.predictions["category"].label in TAXONOMY_B.topics
    assert service.taxonomy("tenant-a")["category"] != service.taxonomy("tenant-b")["category"]
    assert not set(service.taxonomy("tenant-b")["priority"] or []) & set(TAXONOMY_A.priorities)


def test_tenant_without_a_passing_model_returns_no_model(models_dir: Path) -> None:
    result = InferenceService(models_dir, INF).predict("tenant-rand", BILLING, BILLING_BODY)
    assert all(p.status == "no_model" and p.label is None for p in result.predictions.values())


def test_low_confidence_is_flagged_but_label_is_returned(models_dir: Path) -> None:
    strict = InferenceConfig(low_confidence_threshold=1.0, top_k=3, cache_size=8)
    result = InferenceService(models_dir, strict).predict("tenant-a", BILLING, BILLING_BODY)
    assert all(p.status == "low_confidence" and p.label for p in result.predictions.values())


def test_unknown_or_unsafe_tenant_is_rejected(models_dir: Path) -> None:
    service = InferenceService(models_dir, INF)
    with pytest.raises(UnknownTenantError):
        service.predict("tenant-zzz", "x", "y")
    for bad in ("../tenant-a", "tenant-a/../tenant-b", ""):
        with pytest.raises(ValueError):
            service.predict(bad, "x", "y")


def test_empty_ticket_is_rejected(models_dir: Path) -> None:
    with pytest.raises(ValueError):
        InferenceService(models_dir, INF).predict("tenant-a", "  ", "")


def test_models_are_cached_after_first_load(models_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = service_module.load_version
    monkeypatch.setattr(service_module, "load_version", lambda *a: calls.append(a) or real(*a))
    service = InferenceService(models_dir, INF)
    service.predict("tenant-a", BILLING, BILLING_BODY)
    first = len(calls)
    service.predict("tenant-a", "Please add dark mode", "It would help us a lot.")
    assert first >= 1 and len(calls) == first  # second ticket caused no new loads


def test_tenant_list_contains_only_folders_with_valid_ids(models_dir: Path) -> None:
    (models_dir / "Bad Name").mkdir()
    assert InferenceService(models_dir, INF).tenants() == ["tenant-a", "tenant-b", "tenant-rand"]
