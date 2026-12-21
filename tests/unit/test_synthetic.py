"""Tests for the SYNTHETIC generator. They test the generator, not any model."""

import re
from collections import Counter

from aitc.synthetic.generator import (
    TenantSpec,
    counterfactual_pairs,
    generate_tenant,
    misleading_variants,
    typo_variants,
    with_label_noise,
)
from aitc.synthetic.vocab import TAXONOMY_A, TAXONOMY_B

CLEAN = TenantSpec("t-clean", TAXONOMY_A, 1500, seed=11)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def _keyword_accuracy(tickets) -> float:
    """Guess category from title words only. High when labels follow the text."""
    vocab = {cat: set().union(*(_words(s) for s in topic.subjects)) for cat, topic in TAXONOMY_A.topics.items()}
    hits = 0
    for t in tickets:
        guess = max(vocab, key=lambda c: len(vocab[c] & _words(t.row["title"])))
        hits += guess == t.row["category"]
    return hits / len(tickets)


def test_generation_is_deterministic() -> None:
    first = [t.row for t in generate_tenant(CLEAN)]
    second = [t.row for t in generate_tenant(CLEAN)]
    assert first == second


def test_rows_have_contract_columns_unique_ids_and_synthetic_flag() -> None:
    rows = [t.row for t in generate_tenant(CLEAN)]
    assert len(rows) == 1500
    assert len({r["ticket_id"] for r in rows}) == 1500
    assert all(r["is_synthetic"] == "true" for r in rows)
    assert {"title", "description", "category", "priority", "group", "created_at"} <= set(rows[0])


def test_labels_stay_inside_the_tenants_taxonomy() -> None:
    rows = [t.row for t in generate_tenant(CLEAN)]
    assert {r["category"] for r in rows} <= set(TAXONOMY_A.topics)
    assert {r["priority"] for r in rows} <= set(TAXONOMY_A.priorities)
    assert {r["group"] for r in rows} <= set(TAXONOMY_A.groups)


def test_other_taxonomy_shares_no_labels_with_the_first() -> None:
    rows = [t.row for t in generate_tenant(TenantSpec("t-other", TAXONOMY_B, 700, seed=15))]
    assert not {r["category"] for r in rows} & set(TAXONOMY_A.topics)
    assert not {r["priority"] for r in rows} & set(TAXONOMY_A.priorities)
    assert not {r["group"] for r in rows} & set(TAXONOMY_A.groups)


def test_text_predicts_labels_in_clean_tenant_but_not_in_random_tenant() -> None:
    clean = generate_tenant(CLEAN)
    random_labels = generate_tenant(TenantSpec("t-rand", TAXONOMY_A, 800, seed=13, random_labels=True))
    assert _keyword_accuracy(clean) > 0.8
    assert _keyword_accuracy(random_labels) < 0.4


def test_imbalanced_tenant_is_dominated_by_one_category() -> None:
    spec = TenantSpec("t-imb", TAXONOMY_A, 1000, seed=14, category_weights=(0.90, 0.08, 0.01, 0.006, 0.004))
    counts = Counter(t.row["category"] for t in generate_tenant(spec))
    assert counts.most_common(1)[0][1] / 1000 > 0.8


def test_missing_category_rate_is_close_to_setting() -> None:
    rows = [t.row for t in generate_tenant(TenantSpec("t-miss", TAXONOMY_A, 1000, seed=16, missing_category=0.9))]
    blank = sum(1 for r in rows if r["category"] == "") / 1000
    assert 0.85 < blank < 0.95


def test_label_noise_matches_requested_rate() -> None:
    for noise in (0.10, 0.40):
        tickets = generate_tenant(with_label_noise(CLEAN, noise))
        wrong = sum(1 for t in tickets if t.row["category"] != t.true["category"]) / len(tickets)
        assert abs(wrong - noise) < 0.05


def test_counterfactual_twin_changes_only_the_intended_label() -> None:
    rows = counterfactual_pairs(CLEAN, generate_tenant(CLEAN), 50)
    originals = {(r["pair_id"], r["kind"]): r for r in rows if r["variant"] == "original"}
    for twin in (r for r in rows if r["variant"] == "counterfactual"):
        base = originals[(twin["pair_id"], twin["kind"])]
        if twin["kind"] == "category":
            assert twin["expected_category"] != base["expected_category"]
            assert twin["expected_priority"] == base["expected_priority"]
        else:
            assert twin["expected_priority"] != base["expected_priority"]
            assert twin["expected_category"] == base["expected_category"]


def test_typo_and_misleading_variants_keep_expected_labels() -> None:
    tickets = generate_tenant(CLEAN)
    typos = typo_variants(CLEAN, tickets, 100)
    changed = sum(1 for r, t in zip(typos, tickets) if r["description"] != t.parts.description())
    assert changed > 50
    assert all(r["expected_category"] == t.true["category"] for r, t in zip(typos, tickets))
    for row in misleading_variants(CLEAN, tickets, 50):
        assert row["description"].endswith("question.")
