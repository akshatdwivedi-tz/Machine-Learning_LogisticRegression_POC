"""Generator for SYNTHETIC tickets with known hidden rules. For testing only.

Hidden rules (the ground truth a correct pipeline should recover):
  * category follows the topic sentence and subject of the ticket,
  * priority follows the urgency sentence,
  * group follows the category (routing table), except some highest-priority
    tickets go to the escalation group, and a few follow no rule.
Noise knobs make the task harder: topic mixing, weak urgency, label noise.
Output is deterministic for a given seed and uses no real text.
"""

from __future__ import annotations

import dataclasses
import random
from dataclasses import dataclass
from datetime import date, timedelta

from aitc.synthetic.vocab import CLOSERS, DEPARTMENTS, FILLER, OPENERS, PRODUCTS, URGENCY, URGENCY_TAGS, Taxonomy

PRIORITY_WEIGHTS = (0.25, 0.45, 0.20, 0.10)
EMPTY_DESCRIPTION_RATE = 0.05
FILLER_RATE = 0.5
ESCALATION_RATE = 0.7
ROUTING_FOLLOW_RATE = 0.9
START = date(2026, 1, 1)
SPAN_DAYS = 330


@dataclass(frozen=True)
class TenantSpec:
    """Everything that defines one synthetic tenant."""

    name: str
    taxonomy: Taxonomy
    n: int
    seed: int
    category_weights: tuple[float, ...] | None = None
    label_noise: float = 0.05  # share of recorded labels replaced by a wrong label
    topic_mixing: float = 0.15  # share of tickets whose body sentence comes from another category
    urgency_signal: float = 0.85  # share of tickets whose urgency sentence matches the priority
    random_labels: bool = False  # labels unrelated to the text
    missing_category: float = 0.0  # share of tickets with a blank category
    terse_rate: float = 0.25  # share of tickets written short: no greeting, filler or sign-off
    title_tag_rate: float = 0.30  # share of titles that carry an urgency tag such as "asap"
    typo_rate: float = 0.08  # share of tickets with swapped letters inside some words


@dataclass(frozen=True)
class Parts:
    """The building blocks of one ticket text, kept so variants can change one block."""

    subject: str
    opener: str
    topic: str
    topic_source: str
    filler: str
    urgency: str
    urgency_rank: int
    closer: str
    terse: bool = False  # short style: only the topic and urgency sentences
    tag: str = ""  # optional urgency tag appended to the title, e.g. "asap"

    def title(self) -> str:
        return f"{self.subject} {self.tag}".strip()

    def description(self) -> str:
        if self.terse:
            return " ".join(p for p in (self.topic, self.urgency) if p)
        return " ".join(p for p in (self.opener, self.topic, self.filler, self.urgency, self.closer) if p)


@dataclass(frozen=True)
class SyntheticTicket:
    """One generated ticket: the visible row, its text parts and the noise-free labels."""

    row: dict[str, str]
    parts: Parts
    true: dict[str, str]


def _fill(rng: random.Random, template: str) -> str:
    return template.format(
        product=rng.choice(PRODUCTS),
        code=f"E{rng.randint(100, 999)}",
        order=f"ORD-{rng.randint(10000, 99999)}",
        amount=f"${rng.randint(10, 500)}.00",
        dept=rng.choice(DEPARTMENTS),
    )


def _compose(rng: random.Random, spec: TenantSpec, category: str, rank: int) -> Parts:
    topics = spec.taxonomy.topics
    source = category
    if rng.random() < spec.topic_mixing:
        source = rng.choice([c for c in topics if c != category])
    urgency_rank = rank if rng.random() < spec.urgency_signal else rng.randrange(len(URGENCY))
    tag = rng.choice(URGENCY_TAGS[urgency_rank]) if rng.random() < spec.title_tag_rate else ""
    return Parts(
        tag=tag,
        subject=_fill(rng, rng.choice(topics[category].subjects)),
        opener=rng.choice(OPENERS),
        topic=_fill(rng, rng.choice(topics[source].sentences)),
        topic_source=source,
        filler=_fill(rng, rng.choice(FILLER)) if rng.random() < FILLER_RATE else "",
        urgency=rng.choice(URGENCY[urgency_rank]),
        urgency_rank=urgency_rank,
        closer=rng.choice(CLOSERS),
        terse=rng.random() < spec.terse_rate,
    )


def _true_group(rng: random.Random, tax: Taxonomy, category: str, rank: int) -> str:
    if tax.escalation_group and rank == len(tax.priorities) - 1 and rng.random() < ESCALATION_RATE:
        return tax.escalation_group
    if rng.random() < ROUTING_FOLLOW_RATE:
        return tax.route[category]
    return rng.choice(tax.groups)


def _maybe_flip(rng: random.Random, value: str, options: tuple[str, ...] | list[str], rate: float) -> str:
    if rng.random() < rate:
        return rng.choice([o for o in options if o != value])
    return value


def generate_tenant(spec: TenantSpec) -> list[SyntheticTicket]:
    """Generate `spec.n` tickets for one tenant."""
    rng = random.Random(spec.seed)
    tax = spec.taxonomy
    cats = list(tax.topics)
    tickets: list[SyntheticTicket] = []
    for i in range(spec.n):
        category = rng.choices(cats, weights=spec.category_weights, k=1)[0]
        rank = rng.choices(range(len(tax.priorities)), weights=PRIORITY_WEIGHTS, k=1)[0]
        parts = _compose(rng, spec, category, rank)
        true = {"category": category, "priority": tax.priorities[rank], "group": _true_group(rng, tax, category, rank)}
        if spec.random_labels:
            shown = {"category": rng.choice(cats), "priority": rng.choice(tax.priorities), "group": rng.choice(tax.groups)}
        else:
            shown = {
                "category": _maybe_flip(rng, true["category"], cats, spec.label_noise),
                "priority": _maybe_flip(rng, true["priority"], tax.priorities, spec.label_noise),
                "group": _maybe_flip(rng, true["group"], tax.groups, spec.label_noise),
            }
        if rng.random() < spec.missing_category:
            shown["category"] = ""
        description = "" if rng.random() < EMPTY_DESCRIPTION_RATE else parts.description()
        title = parts.title()
        if rng.random() < spec.typo_rate:  # a person typing fast: swapped letters in a few words
            title, description = _typo(rng, title, 0.2), _typo(rng, description, 0.15)
        row = {
            "ticket_id": f"{spec.name}-{i:05d}",
            "title": title,
            "description": description,
            **shown,
            "created_at": (START + timedelta(days=i * SPAN_DAYS // max(spec.n, 1))).isoformat(),
            "is_synthetic": "true",
        }
        tickets.append(SyntheticTicket(row, parts, true))
    return tickets


def with_label_noise(spec: TenantSpec, noise: float) -> TenantSpec:
    """Copy of `spec` with a different label-noise rate (for the noise sweep)."""
    return dataclasses.replace(spec, name=f"{spec.name}__noise{round(noise * 100)}", label_noise=noise)


def counterfactual_pairs(spec: TenantSpec, tickets: list[SyntheticTicket], count: int) -> list[dict[str, str]]:
    """Pairs that differ in ONE block: the topic (category twin) or the urgency (priority twin).

    Only tickets whose text really matches their labels are used. Rows carry the
    label each version SHOULD get. Test data only, never for training.
    """
    rng = random.Random(spec.seed + 1)
    tax = spec.taxonomy
    clean = [t for t in tickets if t.parts.topic_source == t.true["category"]
             and t.parts.urgency_rank == tax.priorities.index(t.true["priority"])]
    rows: list[dict[str, str]] = []
    for k, t in enumerate(clean[:count]):
        other = rng.choice([c for c in tax.topics if c != t.true["category"]])
        twin = dataclasses.replace(
            t.parts,
            subject=_fill(rng, rng.choice(tax.topics[other].subjects)),
            topic=_fill(rng, rng.choice(tax.topics[other].sentences)),
        )
        other_rank = rng.choice([r for r in range(len(tax.priorities)) if r != t.parts.urgency_rank])
        # The twin drops the title tag so the ONLY difference is the urgency sentence.
        urgent_twin = dataclasses.replace(t.parts, urgency=rng.choice(URGENCY[other_rank]), urgency_rank=other_rank, tag="")
        for kind, variant, parts, cat, prio in (
            ("category", "original", t.parts, t.true["category"], t.true["priority"]),
            ("category", "counterfactual", twin, other, t.true["priority"]),
            ("priority", "original", t.parts, t.true["category"], t.true["priority"]),
            ("priority", "counterfactual", urgent_twin, t.true["category"], tax.priorities[other_rank]),
        ):
            rows.append({"pair_id": f"{k:04d}", "kind": kind, "variant": variant, "title": parts.title(),
                         "description": parts.description(), "expected_category": cat, "expected_priority": prio,
                         "is_synthetic": "true"})
    return rows


def _typo(rng: random.Random, text: str, rate: float) -> str:
    out = []
    for word in text.split(" "):
        if len(word) > 4 and rng.random() < rate:
            i = rng.randrange(1, len(word) - 2)
            word = word[:i] + word[i + 1] + word[i] + word[i + 2:]
        out.append(word)
    return " ".join(out)


def typo_variants(spec: TenantSpec, tickets: list[SyntheticTicket], count: int, rate: float = 0.08) -> list[dict[str, str]]:
    """Same tickets with swapped letters inside words. Expected labels are the true labels."""
    rng = random.Random(spec.seed + 2)
    return [{"ticket_id": t.row["ticket_id"], "title": _typo(rng, t.parts.title(), rate),
             "description": _typo(rng, t.parts.description(), rate),
             "expected_category": t.true["category"], "expected_priority": t.true["priority"],
             "is_synthetic": "true"} for t in tickets[:count]]


def misleading_variants(spec: TenantSpec, tickets: list[SyntheticTicket], count: int) -> list[dict[str, str]]:
    """Adds a sentence that names ANOTHER category but denies it. Expected labels do not change."""
    rng = random.Random(spec.seed + 3)
    rows = []
    for t in tickets[:count]:
        other = rng.choice([c for c in spec.taxonomy.topics if c != t.true["category"]])
        rows.append({"ticket_id": t.row["ticket_id"], "title": t.parts.title(),
                     "description": f"{t.parts.description()} This is not a {other.lower()} question.",
                     "expected_category": t.true["category"], "expected_priority": t.true["priority"],
                     "is_synthetic": "true"})
    return rows
