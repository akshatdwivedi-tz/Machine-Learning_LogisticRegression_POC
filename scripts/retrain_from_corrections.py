"""Retrain tenants whose users have corrected suggestions in the app since the last run. Run it by hand.

Usage (project root):
    $env:PYTHONPATH = "src"
    .venv\\Scripts\\python.exe scripts\\retrain_from_corrections.py --input data\\synthetic\\synthetic_tenants.xlsx
    .venv\\Scripts\\python.exe scripts\\retrain_from_corrections.py --input ... --dry-run     # only show what would happen

For each tenant in the workbook (the base data):
  1. read the tickets users corrected in the app (AITC_TICKETS_DIR);
  2. skip the tenant when nothing new was corrected since its last run (use --force to override);
  3. mask the corrected text, add the corrections to the base data, train the three models;
  4. a new model goes live only if it passes the quality gate AND is not worse than the live model.
The "last run" marker is saved after a run finishes, whether or not the new models went live.
Environment variables (see .env.example): AITC_MODELS_DIR, AITC_TRAINING_CONFIG, AITC_TICKETS_DIR.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aitc.data.loader import load_tenant_sheets
from aitc.data.masking import Masker
from aitc.envutil import load_env_file, require_env
from aitc.tickets.corrections import has_new_corrections, merge_corrections, read_watermark, write_watermark
from aitc.tickets.store import TicketStore
from aitc.training.config import load_training_config
from aitc.training.pipeline import train_tenant

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="workbook with the base training data, one sheet per tenant")
    parser.add_argument("--tenants", nargs="*", help="only these tenants")
    parser.add_argument("--force", action="store_true", help="retrain even when there are no new corrections")
    parser.add_argument("--dry-run", action="store_true", help="show what would be retrained; train and save nothing")
    args = parser.parse_args()

    load_env_file(ROOT / ".env")
    models_dir = Path(require_env("AITC_MODELS_DIR"))
    tickets_dir = Path(require_env("AITC_TICKETS_DIR"))
    cfg = load_training_config(Path(require_env("AITC_TRAINING_CONFIG")))
    store = TicketStore(tickets_dir)
    masker = Masker([])  # patterns only (email, link, phone, long number); see aitc.tickets.corrections

    for tenant_id, base in load_tenant_sheets(args.input, args.tenants).items():
        rows = store.corrected(tenant_id)
        watermark = read_watermark(tickets_dir, tenant_id)
        if not rows:
            print(f"{tenant_id:28s} skip: no corrected tickets")
            continue
        if not args.force and not has_new_corrections(rows, watermark):
            print(f"{tenant_id:28s} skip: no corrections newer than ticket #{watermark} (use --force to retrain anyway)")
            continue
        merged, info = merge_corrections(base, rows, masker)
        print(f"{tenant_id:28s} corrections: {info.corrections} texts; taught {info.taught}; "
              f"replaced {info.replaced_base_rows} base rows, added {info.appended_rows} new rows")
        if args.dry_run:
            print(f"{'':28s} dry run: nothing trained")
            continue
        for r in train_tenant(tenant_id, merged, cfg, models_dir):
            m = r.metrics
            score = f"acc {m['accuracy']:.2f} macroF1 {m['macro_f1']:.2f} (baseline {m['baseline_macro_f1']:.2f})" if m else ""
            print(f"{'':28s} {r.target:9s} {r.status:8s} {score} {'; '.join(r.reasons)}")
        write_watermark(tickets_dir, tenant_id, max(row["id"] for row in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
