"""Ticket storage: one SQLite file per tenant, so one tenant's rows can never appear in another's queries."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aitc.data.split import TARGETS
from aitc.tenants import tenant_dir

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL, description TEXT NOT NULL,
    category TEXT, priority TEXT, group_name TEXT,
    pred_category TEXT, pred_priority TEXT, pred_group TEXT,
    conf_category REAL, conf_priority REAL, conf_group REAL,
    corrected_category INTEGER NOT NULL, corrected_priority INTEGER NOT NULL, corrected_group INTEGER NOT NULL,
    model_versions TEXT NOT NULL, created_at TEXT NOT NULL)
"""
_LIST_SQL = ("SELECT id, title, description, category, priority, group_name, corrected_category, corrected_priority, "
             "corrected_group, model_versions, created_at FROM tickets ORDER BY id DESC LIMIT ?")


@dataclass(frozen=True)
class NewTicket:
    """A ticket as submitted: the user's final labels next to what the model suggested."""

    title: str
    description: str
    final: dict[str, str | None]
    predicted: dict[str, str | None]
    confidence: dict[str, float | None]
    model_versions: dict[str, str | None]


def _row(row: sqlite3.Row, tenant_id: str) -> dict[str, Any]:
    return {
        "id": row["id"], "tenant_id": tenant_id, "title": row["title"], "description": row["description"],
        "category": row["category"], "priority": row["priority"], "group": row["group_name"],
        "was_corrected": {t: bool(row[f"corrected_{t}"]) for t in TARGETS},
        "model_versions": json.loads(row["model_versions"]), "created_at": row["created_at"],
    }


class TicketStore:
    """Creates and lists tickets for one tenant at a time."""

    def __init__(self, base_dir: Path) -> None:
        self._base = base_dir

    def _connect(self, tenant_id: str) -> sqlite3.Connection:
        folder = tenant_dir(self._base, tenant_id)
        folder.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(folder / "tickets.sqlite3")
        conn.row_factory = sqlite3.Row
        conn.execute(_SCHEMA)
        return conn

    def add(self, tenant_id: str, ticket: NewTicket) -> dict[str, Any]:
        """Save a ticket and return it as stored. `was_corrected` is computed here, not trusted from the client."""
        corrected = {t: (ticket.final[t] or None) != (ticket.predicted[t] or None) for t in TARGETS}
        with closing(self._connect(tenant_id)) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO tickets (title, description, category, priority, group_name, "
                "pred_category, pred_priority, pred_group, conf_category, conf_priority, conf_group, "
                "corrected_category, corrected_priority, corrected_group, model_versions, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ticket.title, ticket.description, ticket.final["category"], ticket.final["priority"],
                 ticket.final["group"], ticket.predicted["category"], ticket.predicted["priority"],
                 ticket.predicted["group"], ticket.confidence["category"], ticket.confidence["priority"],
                 ticket.confidence["group"], int(corrected["category"]), int(corrected["priority"]),
                 int(corrected["group"]), json.dumps(ticket.model_versions),
                 datetime.now(timezone.utc).isoformat()))
            row = conn.execute("SELECT * FROM tickets WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return _row(row, tenant_id)

    def corrected(self, tenant_id: str) -> list[dict[str, Any]]:
        """Every ticket of one tenant where the user changed at least one suggestion, oldest first.

        Read-only: a tenant with no ticket file gives an empty list and no file is created.
        """
        path = tenant_dir(self._base, tenant_id) / "tickets.sqlite3"
        if not path.is_file():
            return []
        with closing(self._connect(tenant_id)) as conn:
            rows = conn.execute("SELECT * FROM tickets WHERE corrected_category = 1 OR corrected_priority = 1 "
                                "OR corrected_group = 1 ORDER BY id ASC")
            return [_row(r, tenant_id) for r in rows]

    def list(self, tenant_id: str, limit: int) -> list[dict[str, Any]]:
        """Most recent tickets of one tenant, newest first."""
        with closing(self._connect(tenant_id)) as conn:
            return [_row(r, tenant_id) for r in conn.execute(_LIST_SQL, (limit,))]
