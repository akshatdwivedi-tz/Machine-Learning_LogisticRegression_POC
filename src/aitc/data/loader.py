"""Load per-tenant ticket sheets from an Excel workbook (one sheet per tenant)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("title", "description", "category", "priority", "group")


def load_tenant_sheets(path: Path, tenants: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Return {tenant: DataFrame}. All cells are strings and blanks are empty strings."""
    sheets = pd.read_excel(path, sheet_name=None, dtype=str, keep_default_na=False)
    result: dict[str, pd.DataFrame] = {}
    for name, frame in sheets.items():
        if tenants is not None and name not in tenants:
            continue
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"Sheet {name!r} is missing required columns: {missing}")
        result[name] = frame
    if tenants is not None and (absent := set(tenants) - set(result)):
        raise ValueError(f"Tenants not found in {path.name}: {sorted(absent)}")
    return result
