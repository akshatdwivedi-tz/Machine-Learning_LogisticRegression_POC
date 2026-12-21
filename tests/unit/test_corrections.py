"""Tests for learning from corrections: reading them, merging them into training data, and the retrain marker."""

from pathlib import Path

import pandas as pd
import pytest

from aitc.data.masking import Masker
from aitc.tickets.corrections import has_new_corrections, merge_corrections, read_watermark, write_watermark
from aitc.tickets.store import NewTicket, TicketStore

NO_MODEL = {"category": None, "priority": None, "group": None}


def _ticket(title: str, description: str, final: dict, predicted: dict) -> NewTicket:
    return NewTicket(title, description, final, predicted, NO_MODEL, NO_MODEL)


def _labels(category: str | None, priority: str | None, group: str | None) -> dict:
    return {"category": category, "priority": priority, "group": group}


def _base() -> pd.DataFrame:
    return pd.DataFrame([
        {"title": "Charged twice", "description": "refund please", "category": "Billing", "priority": "High",
         "group": "Finance", "is_synthetic": "true"},
        {"title": "Where is my parcel", "description": "not arrived", "category": "Shipping", "priority": "Low",
         "group": "Logistics", "is_synthetic": "true"},
    ])


@pytest.fixture()
def store(tmp_path: Path) -> TicketStore:
    return TicketStore(tmp_path / "tickets")


def test_only_corrected_tickets_are_returned_oldest_first(store: TicketStore) -> None:
    kept = _labels("Billing", "High", "Finance")
    store.add("t-one", _ticket("kept as suggested", "x", kept, kept))
    store.add("t-one", _ticket("fixed category", "x", _labels("Shipping", "High", "Finance"), kept))
    store.add("t-one", _ticket("fixed priority", "x", _labels("Billing", "Low", "Finance"), kept))
    rows = store.corrected("t-one")
    assert [r["title"] for r in rows] == ["fixed category", "fixed priority"]
    assert rows[0]["was_corrected"] == {"category": True, "priority": False, "group": False}


def test_reading_corrections_creates_nothing_for_an_unknown_tenant(store: TicketStore, tmp_path: Path) -> None:
    assert store.corrected("t-none") == []
    assert not (tmp_path / "tickets").exists() or not any((tmp_path / "tickets").iterdir())


def test_a_correction_teaches_only_the_target_that_was_changed(store: TicketStore) -> None:
    suggested = _labels("Billing", "High", "Finance")
    store.add("t-one", _ticket("Card declined", "cannot pay", _labels("Shipping", "High", "Finance"), suggested))
    merged, info = merge_corrections(_base(), store.corrected("t-one"), Masker([]))
    new = merged.iloc[-1]
    assert (new["title"], new["category"]) == ("Card declined", "Shipping")
    assert new["priority"] == "" and new["group"] == ""  # left alone by the user, so not taught
    assert info.taught == {"category": 1, "priority": 0, "group": 0}
    assert info.appended_rows == 1 and info.replaced_base_rows == 0


def test_a_correction_replaces_the_base_label_instead_of_being_dropped_as_a_conflict(store: TicketStore) -> None:
    store.add("t-one", _ticket("Charged twice", "refund please", _labels("Complaint", "High", "Finance"),
                               _labels("Billing", "High", "Finance")))
    merged, info = merge_corrections(_base(), store.corrected("t-one"), Masker([]))
    assert len(merged) == 2  # nothing appended
    assert merged.loc[0, "category"] == "Complaint" and merged.loc[0, "priority"] == "High"
    assert info.replaced_base_rows == 1


def test_the_newest_correction_for_the_same_text_wins(store: TicketStore) -> None:
    suggested = _labels("Billing", "High", "Finance")
    store.add("t-one", _ticket("New text", "d", _labels("Shipping", "High", "Finance"), suggested))
    store.add("t-one", _ticket("New text", "d", _labels("Complaint", "High", "Finance"), suggested))
    merged, info = merge_corrections(_base(), store.corrected("t-one"), Masker([]))
    assert merged.iloc[-1]["category"] == "Complaint" and info.corrections == 1 and info.appended_rows == 1


def test_corrected_text_is_masked_before_use(store: TicketStore) -> None:
    store.add("t-one", _ticket("Mail me at anna@example.com", "call +1 415 555 0100 now",
                               _labels("Shipping", "High", "Finance"), _labels("Billing", "High", "Finance")))
    merged, _ = merge_corrections(_base(), store.corrected("t-one"), Masker([]))
    text = merged.iloc[-1]["title"] + " " + merged.iloc[-1]["description"]
    assert "anna@example.com" not in text and "[EMAIL]" in text and "[PHONE]" in text


def test_new_rows_inherit_the_tenants_synthetic_flag(store: TicketStore) -> None:
    store.add("t-one", _ticket("Brand new", "d", _labels("Shipping", "High", "Finance"),
                               _labels("Billing", "High", "Finance")))
    merged, _ = merge_corrections(_base(), store.corrected("t-one"), Masker([]))
    assert merged.iloc[-1]["is_synthetic"] == "true"


def test_the_base_data_is_not_modified_in_place(store: TicketStore) -> None:
    base = _base()
    store.add("t-one", _ticket("Charged twice", "refund please", _labels("Complaint", "High", "Finance"),
                               _labels("Billing", "High", "Finance")))
    merge_corrections(base, store.corrected("t-one"), Masker([]))
    assert base.loc[0, "category"] == "Billing" and len(base) == 2


def test_retrain_marker_round_trip_and_new_correction_check(tmp_path: Path) -> None:
    assert read_watermark(tmp_path, "t-one") == 0
    write_watermark(tmp_path, "t-one", 7)
    assert read_watermark(tmp_path, "t-one") == 7
    assert read_watermark(tmp_path, "t-two") == 0  # per tenant
    rows = [{"id": 5}, {"id": 7}]
    assert not has_new_corrections(rows, 7)
    assert has_new_corrections(rows + [{"id": 8}], 7)
