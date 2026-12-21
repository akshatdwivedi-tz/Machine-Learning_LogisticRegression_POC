"""Extract tickets from a restored private source database into a MASKED Excel file.

Flow: read-only SQL through `docker exec psql` -> strip HTML -> mask personal
data in memory -> write masked text only. Raw text is never written to disk.
Customer email and name are used only to build the mask list, never output.

Run from the project root:
    $env:PYTHONPATH = "src"; .venv\\Scripts\\python.exe scripts\\extract_to_excel.py
Required environment variables are listed in .env.example (no defaults).
"""

from __future__ import annotations

import csv
import io
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook

from aitc.data.masking import Masker, build_name_list, residual_counts, strip_html
from aitc.envutil import load_env_file, require_env

csv.field_size_limit(2**30)  # some ticket descriptions are very large HTML emails
ROOT = Path(__file__).resolve().parents[1]
MAX_NAME_DOC_FREQ = 0.03  # a word in more than 3% of tickets is not treated as a name
MAX_CELL_CHARS = 32000  # Excel cell limit is 32767
ILLEGAL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

def load_query(env_name: str) -> str:
    """Read one SQL query from the local file whose path is in the environment variable `env_name`.

    The queries name the private source database's tables and columns, so they live in
    local files that are not in Git (see config/local/ in .gitignore).
    The tickets query must return: ticket_id, tenant, subject, description, category, priority,
    group_name, group_id, created_date, channel, excluded_reason, customer_name.
    The names query must return one column called n (every person name to mask).
    """
    return Path(require_env(env_name)).read_text(encoding="utf-8").strip()


HEADER = [
    "ticket_id", "subject", "description", "category", "category_source", "priority",
    "priority_source", "group_name", "group_id_short", "group_source", "created_date",
    "channel", "excluded_reason",
]


def run_query(container: str, user: str, db: str, sql: str) -> list[dict[str, str]]:
    """Run one read-only query inside the container and return rows as dicts."""
    command = ["docker", "exec", "-i", container, "psql", "-U", user, "-d", db,
               "-X", "-q", "--csv", "-v", "ON_ERROR_STOP=1", "-c", sql]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=False)
    if result.returncode != 0:
        raise RuntimeError(f"psql failed: {result.stderr.strip()}")
    return list(csv.DictReader(io.StringIO(result.stdout)))


def cell_text(value: str) -> str:
    """Make text safe for an Excel cell (no control characters, no formulas, length limit)."""
    cleaned = ILLEGAL_CHARS.sub("", value)[:MAX_CELL_CHARS]
    return " " + cleaned if cleaned.startswith("=") else cleaned


def build_tenant_data(
    rows: list[dict[str, str]], masker: Masker
) -> tuple[dict[str, list[list[str]]], dict[str, Counter[str]]]:
    """Return masked sheet rows and statistics per tenant."""
    sheets: dict[str, list[list[str]]] = defaultdict(list)
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        tenant = row["tenant"]
        subject = masker.mask(row["subject"])
        description = masker.mask(strip_html(row["description"]))
        stat = stats[tenant]
        stat["total"] += 1
        for key, value in (subject.counts + description.counts).items():
            stat[f"masked_{key}"] += value
        for key, value in residual_counts(subject.text + "\n" + description.text).items():
            stat[f"residual_{key}"] += value
        usable = not row["excluded_reason"]
        stat["usable" if usable else "excluded"] += 1
        has = {"category": bool(row["category"]), "priority": bool(row["priority"]), "group": bool(row["group_name"])}
        for label, present in has.items():
            if usable and present:
                stat[f"usable_with_{label}"] += 1
        sheets[tenant].append([
            row["ticket_id"], subject.text, description.text,
            row["category"], "human" if has["category"] else "missing",
            row["priority"], "unknown (human or default cannot be told apart)",
            row["group_name"], row["group_id"],
            "human" if has["group"] else ("unnamed id" if row["group_id"] else "missing"),
            row["created_date"], row["channel"], row["excluded_reason"],
        ])
    return sheets, stats


def write_workbook(path: Path, sheets: dict[str, list[list[str]]], stats: dict[str, Counter[str]]) -> None:
    """Write the Summary sheet and one sheet per tenant (largest tenant first)."""
    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    keys = sorted({key for stat in stats.values() for key in stat})
    summary.append(["MASKED export. Names that are not in the database may remain. See the residual_* columns."])
    summary.append(["tenant", *keys])
    ordered = sorted(sheets, key=lambda tenant: -len(sheets[tenant]))
    for tenant in ordered:
        summary.append([tenant, *[stats[tenant][key] for key in keys]])
    for tenant in ordered:
        sheet = workbook.create_sheet(title=tenant)
        sheet.append(HEADER)
        for values in sheets[tenant]:
            sheet.append([cell_text(str(value)) for value in values])
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def main() -> int:
    load_env_file(ROOT / ".env")
    container = require_env("AITC_SOURCE_PG_CONTAINER")
    db = require_env("AITC_SOURCE_PG_DB")
    user = require_env("AITC_SOURCE_PG_USER")
    data_dir = Path(require_env("AITC_DATA_DIR"))

    rows = run_query(container, user, db, load_query("AITC_SOURCE_TICKETS_SQL"))
    raw_names = [r["n"] for r in run_query(container, user, db, load_query("AITC_SOURCE_NAMES_SQL"))]
    texts = [f"{r['subject']} {strip_html(r['description'])}" for r in rows]
    names, skipped = build_name_list(raw_names + [r["customer_name"] for r in rows], texts, MAX_NAME_DOC_FREQ)
    masker = Masker(names)

    sheets, stats = build_tenant_data(rows, masker)
    output = data_dir / "exports" / "tickets_masked.xlsx"
    write_workbook(output, sheets, stats)

    print(f"tickets read: {len(rows)}, tenants: {len(sheets)}")
    print(f"names in mask list: {masker.name_count}, common words skipped: {skipped}")
    for tenant in sorted(stats, key=lambda t: -stats[t]["total"]):
        shown = {k: v for k, v in sorted(stats[tenant].items()) if v}
        print(tenant, shown)
    print(f"written: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
