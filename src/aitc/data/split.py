"""Clean one target's data and split it without leakage.

Order matters: blank labels out, conflicting and duplicate texts out, rare classes
out, and only then split. Doing this before splitting is what keeps the same text
from sitting in both train and test.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

TARGETS = ("category", "priority", "group")


@dataclass(frozen=True)
class CleanReport:
    rows_in: int
    blank_label: int
    conflicts_dropped: int
    duplicates_dropped: int
    rare_classes_dropped: dict[str, int]
    rows_out: int


def clean_target(df: pd.DataFrame, target: str, min_examples: int, policy: str) -> tuple[pd.DataFrame, CleanReport]:
    """Return a frame with columns title, description, <target>, text and a report of what was removed."""
    work = df[["title", "description", target]].copy()
    work[target] = work[target].str.strip()
    work = work[work[target] != ""]
    blank = len(df) - len(work)
    work["text"] = (work["title"].str.strip() + " . " + work["description"].str.strip()).str.strip()
    work["key"] = work["text"].str.lower()
    conflicts = 0
    if policy == "drop":
        conflicting = work.groupby("key")[target].transform("nunique") > 1
        conflicts = int(conflicting.sum())
        work = work[~conflicting]
    before = len(work)
    work = work.drop_duplicates(subset="key", keep="first")
    duplicates = before - len(work)
    counts = work[target].value_counts()
    rare = {str(label): int(n) for label, n in counts[counts < min_examples].items()}
    work = work[~work[target].isin(list(rare))].drop(columns=["key"]).reset_index(drop=True)
    return work, CleanReport(len(df), blank, conflicts, duplicates, rare, len(work))


def split_three(
    work: pd.DataFrame, target: str, seed: int, train_share: float, validation_share: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Split into train, validation and test. Returns (train, val, test, was_stratified).

    Stratified (same class mix in every part) whenever the data allows it.
    """
    rest = 1 - train_share
    classes = work[target].nunique()
    min_count = int(work[target].value_counts().min())
    n_rest = len(work) * rest
    can_stratify = (
        min_count * rest >= 2
        and n_rest * (validation_share / rest) >= classes
        and n_rest * ((rest - validation_share) / rest) >= classes
    )
    for stratified in (True, False) if can_stratify else (False,):
        try:
            train, held = train_test_split(
                work, train_size=train_share, random_state=seed,
                stratify=work[target] if stratified else None)
            val, test = train_test_split(
                held, train_size=validation_share / rest, random_state=seed,
                stratify=held[target] if stratified else None)
            return train, val, test, stratified
        except ValueError:
            continue
    raise ValueError("Could not split the data")
