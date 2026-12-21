"""Turn the corrections users made in the app into extra training rows.

Rules (decided with the project owner):
- every ticket where a user changed a suggestion counts;
- a correction teaches ONLY the target that was changed. The other two labels on that ticket were
  suggestions the user left alone, so they are not treated as confirmed facts;
- text is masked (emails, links, phones, long numbers) before it is used. Names are NOT masked here,
  because no name list is available outside the source database: a known gap;
- a human correction beats an older label: if the same text is already in the base data, its label is
  replaced instead of being dropped as a conflict by the cleaning step;
- if several corrections exist for the same text, the newest one wins.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from aitc.data.masking import Masker
from aitc.data.split import TARGETS
from aitc.tenants import tenant_dir

_STATE_FILE = "retrain_state.json"


@dataclass(frozen=True)
class MergeInfo:
    """What merging corrections into the base data did."""

    corrections: int  # distinct texts that carry at least one correction
    taught: dict[str, int]  # corrected labels per target
    replaced_base_rows: int  # existing base rows whose label was replaced by a correction
    appended_rows: int  # new rows added to the training data


def _key(title: str, description: str) -> str:
    """Same text identity the cleaning step uses (title + ' . ' + description, lower case)."""
    return (title.strip() + " . " + description.strip()).strip().lower()


def merge_corrections(base: pd.DataFrame, rows: list[dict[str, Any]], masker: Masker) -> tuple[pd.DataFrame, MergeInfo]:
    """Return `base` with the corrections applied, plus a summary. `rows` come from `TicketStore.corrected`."""
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:  # oldest first, so a later correction for the same text overwrites an earlier one
        title = masker.mask(row["title"]).text
        description = masker.mask(row["description"]).text
        entry = latest.setdefault(_key(title, description), {"title": title, "description": description, "labels": {}})
        for target in TARGETS:
            value = (row[target] or "").strip()
            if row["was_corrected"][target] and value:
                entry["labels"][target] = value

    merged = base.copy()
    base_keys = (merged["title"].str.strip() + " . " + merged["description"].str.strip()).str.strip().str.lower()
    synthetic_flag = None
    if "is_synthetic" in merged.columns:
        synthetic_flag = "true" if bool((merged["is_synthetic"] == "true").all()) else "false"
    taught: Counter[str] = Counter()
    replaced = 0
    new_rows: list[dict[str, str]] = []
    for key, entry in latest.items():
        labels: dict[str, str] = entry["labels"]
        if not labels:
            continue
        taught.update(labels.keys())
        match = base_keys == key
        if match.any():
            for target, value in labels.items():
                merged.loc[match, target] = value
            replaced += int(match.sum())
            continue
        new = {column: "" for column in merged.columns}
        new.update({"title": entry["title"], "description": entry["description"], **labels})
        if synthetic_flag is not None:
            new["is_synthetic"] = synthetic_flag  # keeps the tenant's "invented data" flag: see module docs
        new_rows.append(new)
    if new_rows:
        merged = pd.concat([merged, pd.DataFrame(new_rows)], ignore_index=True)
    info = MergeInfo(sum(1 for e in latest.values() if e["labels"]), {t: taught[t] for t in TARGETS},
                     replaced, len(new_rows))
    return merged, info


def read_watermark(tickets_dir: Path, tenant_id: str) -> int:
    """Highest ticket id whose corrections were already used for a retraining run (0 = never retrained)."""
    path = tenant_dir(tickets_dir, tenant_id) / _STATE_FILE
    if not path.is_file():
        return 0
    return int(json.loads(path.read_text(encoding="utf-8"))["last_ticket_id"])


def write_watermark(tickets_dir: Path, tenant_id: str, last_ticket_id: int) -> None:
    """Remember how far corrections have been used. Written after a run, whether it passed the gate or not."""
    folder = tenant_dir(tickets_dir, tenant_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / _STATE_FILE).write_text(json.dumps({"last_ticket_id": last_ticket_id}), encoding="utf-8")


def has_new_corrections(rows: list[dict[str, Any]], watermark: int) -> bool:
    """True if any corrected ticket is newer than the last retraining run."""
    return any(row["id"] > watermark for row in rows)
