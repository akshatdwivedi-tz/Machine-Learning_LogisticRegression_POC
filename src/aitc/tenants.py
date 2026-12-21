"""Tenant id validation and safe path building (tenant isolation)."""

from __future__ import annotations

import re
from pathlib import Path

TENANT_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{1,40}$"
_TENANT_ID = re.compile(TENANT_ID_PATTERN)


def validate_tenant_id(tenant_id: str) -> str:
    """Return the id if it is a safe tenant id, else raise ValueError."""
    if not isinstance(tenant_id, str) or not _TENANT_ID.fullmatch(tenant_id):
        raise ValueError(f"Invalid tenant id: {tenant_id!r}")
    return tenant_id


def tenant_dir(base: Path, tenant_id: str) -> Path:
    """Folder of one tenant under `base`. Always inside `base`, never outside."""
    validate_tenant_id(tenant_id)
    root = base.resolve()
    path = (root / tenant_id).resolve()
    if path.parent != root:
        raise ValueError(f"Tenant path escapes the base folder: {tenant_id!r}")
    return path
