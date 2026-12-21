"""API tests (models trained on SYNTHETIC tenants). They test the HTTP layer, not model quality."""

import logging
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aitc.api.app import create_app
from aitc.inference.config import InferenceConfig
from aitc.synthetic.generator import TenantSpec, generate_tenant
from aitc.synthetic.vocab import TAXONOMY_A, TAXONOMY_B
from aitc.training.config import load_training_config
from aitc.training.pipeline import train_tenant

ROOT = Path(__file__).resolve().parents[2]
CFG = load_training_config(ROOT / "config" / "training.toml")
INF = InferenceConfig(low_confidence_threshold=0.5, top_k=3, cache_size=8)
BODY = {"title": "Charged twice for invoice ORD-20001", "description": "Please refund the duplicate payment."}
BASE = "/api/v1"


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("models")
    for spec in (TenantSpec("tenant-a", TAXONOMY_A, 1200, seed=11),
                 TenantSpec("tenant-b", TAXONOMY_B, 800, seed=15),
                 TenantSpec("tenant-rand", TAXONOMY_A, 800, seed=13, random_labels=True)):
        train_tenant(spec.name, pd.DataFrame([t.row for t in generate_tenant(spec)]), CFG, directory)
    return directory


@pytest.fixture()
def client(models_dir: Path, tmp_path: Path) -> TestClient:
    return TestClient(create_app(models_dir, tmp_path / "tickets", INF))


def _create(client: TestClient, tenant: str, **overrides: object) -> dict:
    predicted = client.post(f"{BASE}/tenants/{tenant}/predict", json=BODY).json()["predictions"]
    body = {**BODY, "category": predicted["category"]["label"], "priority": predicted["priority"]["label"],
            "group": predicted["group"]["label"],
            "predictions_snapshot": {t: predicted[t]["label"] for t in ("category", "priority", "group")},
            "confidences": {t: predicted[t]["confidence"] for t in ("category", "priority", "group")},
            "model_versions": {t: predicted[t]["model_version"] for t in ("category", "priority", "group")}}
    return client.post(f"{BASE}/tenants/{tenant}/tickets", json={**body, **overrides})


def test_health_and_tenants(client: TestClient) -> None:
    assert client.get(f"{BASE}/health").json() == {"status": "ok"}
    assert client.get(f"{BASE}/tenants").json()["tenants"] == ["tenant-a", "tenant-b", "tenant-rand"]


def test_taxonomy_shows_labels_or_none_per_tenant(client: TestClient) -> None:
    a = client.get(f"{BASE}/tenants/tenant-a/taxonomy").json()
    assert a["is_synthetic"] is True and "Billing" in a["taxonomy"]["category"]
    assert client.get(f"{BASE}/tenants/tenant-rand/taxonomy").json()["taxonomy"] == {
        "category": None, "priority": None, "group": None}


def test_predict_returns_label_confidence_and_status(client: TestClient) -> None:
    category = client.post(f"{BASE}/tenants/tenant-a/predict", json=BODY).json()["predictions"]["category"]
    assert category["label"] == "Billing" and 0 < category["confidence"] <= 1 and category["status"] == "ok"


def test_errors_use_one_shape(client: TestClient) -> None:
    unknown = client.post(f"{BASE}/tenants/tenant-zzz/predict", json=BODY)
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "unknown_tenant"
    bad_id = client.post(f"{BASE}/tenants/BAD_ID/predict", json=BODY)
    assert bad_id.status_code == 422 and bad_id.json()["error"]["code"] == "validation_error"
    empty = client.post(f"{BASE}/tenants/tenant-a/predict", json={"title": " ", "description": ""})
    assert empty.status_code == 422 and empty.json()["error"]["details"]


def test_validation_errors_do_not_echo_ticket_text(client: TestClient) -> None:
    response = client.post(f"{BASE}/tenants/tenant-a/predict", json={"title": "ok", "description": "zq" * 10001})
    assert response.status_code == 422 and "zqzq" not in response.text


def test_create_ticket_records_what_the_user_corrected(client: TestClient) -> None:
    kept = _create(client, "tenant-a")
    assert kept.status_code == 201 and not any(kept.json()["was_corrected"].values())
    changed = _create(client, "tenant-a", group="Product")
    assert changed.json()["group"] == "Product" and changed.json()["was_corrected"]["group"] is True
    assert changed.json()["was_corrected"]["category"] is False
    listing = client.get(f"{BASE}/tenants/tenant-a/tickets").json()["tickets"]
    assert [t["id"] for t in listing] == [2, 1]


def test_tickets_are_isolated_per_tenant(client: TestClient, tmp_path: Path) -> None:
    assert _create(client, "tenant-a").status_code == 201
    assert client.get(f"{BASE}/tenants/tenant-b/tickets").json()["tickets"] == []
    assert len(client.get(f"{BASE}/tenants/tenant-a/tickets").json()["tickets"]) == 1


def test_labels_outside_the_tenants_taxonomy_are_rejected(client: TestClient) -> None:
    wrong = _create(client, "tenant-a", category="Hardware")  # a label of another tenant
    assert wrong.status_code == 422 and wrong.json()["error"]["code"] == "label_not_allowed"
    no_model = client.post(f"{BASE}/tenants/tenant-rand/tickets", json={**BODY, "category": "Billing"})
    assert no_model.status_code == 422
    blank_ok = client.post(f"{BASE}/tenants/tenant-rand/tickets", json=BODY)
    assert blank_ok.status_code == 201 and blank_ok.json()["category"] is None


def test_unknown_tenant_never_creates_a_ticket_store(models_dir: Path, tmp_path: Path) -> None:
    tickets = tmp_path / "tickets"
    client = TestClient(create_app(models_dir, tickets, INF))
    assert client.get(f"{BASE}/tenants/tenant-zzz/tickets").status_code == 404
    assert client.post(f"{BASE}/tenants/tenant-zzz/tickets", json=BODY).status_code == 404
    assert not tickets.exists() or not any(tickets.iterdir())


def test_page_and_security_headers_are_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "<title>Ticket classifier</title>" in page.text
    assert page.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in page.headers["content-security-policy"]


def test_logs_contain_no_ticket_text(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    secret = "unique-ticket-phrase-xyz"
    with caplog.at_level(logging.INFO, logger="aitc.api"):
        client.post(f"{BASE}/tenants/tenant-a/predict", json={"title": secret, "description": secret})
        _create(client, "tenant-a", title=secret)
    assert "predict tenant=tenant-a" in caplog.text and secret not in caplog.text
