"""Generate SYNTHETIC benchmark tenants and write them to Excel (testing only).

Outputs under <AITC_DATA_DIR>/synthetic/ (gitignored):
  synthetic_tenants.xlsx          one sheet per tenant: the training source
  synthetic_noise_sweep.xlsx      synth-clean-large with 10/20/40% wrong labels
  synthetic_robustness_tests.xlsx counterfactual, typo and misleading variants (test only)
  synthetic_manifest.json         hidden rules and EXPECTED outcomes (expectations, not results)

Run from the project root:
    $env:PYTHONPATH = "src"; .venv\\Scripts\\python.exe scripts\\generate_synthetic.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

from openpyxl import Workbook

from aitc.envutil import load_env_file, require_env
from aitc.synthetic.generator import (
    SyntheticTicket,
    TenantSpec,
    counterfactual_pairs,
    generate_tenant,
    misleading_variants,
    typo_variants,
    with_label_noise,
)
from aitc.synthetic.vocab import TAXONOMY_A, TAXONOMY_B

ROOT = Path(__file__).resolve().parents[1]
TENANT_COLUMNS = ["ticket_id", "title", "description", "category", "priority", "group", "created_at", "is_synthetic"]
NOISE_LEVELS = (0.10, 0.20, 0.40)
VARIANT_COUNT = 200

# (spec, expectations). Expectations are what a correct pipeline SHOULD do; they are tests, not results.
TENANTS: list[tuple[TenantSpec, dict[str, str]]] = [
    (TenantSpec("synth-clean-large", TAXONOMY_A, 1500, seed=11),
     {"category": "pass", "priority": "pass", "group": "pass"}),
    (TenantSpec("synth-small", TAXONOMY_A, 60, seed=12),
     {"category": "fail: too little data", "priority": "fail: too little data", "group": "fail: too little data"}),
    (TenantSpec("synth-random-labels", TAXONOMY_A, 800, seed=13, random_labels=True),
     {"category": "fail: no better than majority", "priority": "fail: no better than majority",
      "group": "fail: no better than majority"}),
    (TenantSpec("synth-imbalanced", TAXONOMY_A, 1000, seed=14, category_weights=(0.90, 0.08, 0.01, 0.006, 0.004)),
     {"category": "rare-class policy applies; accuracy alone must not pass it", "priority": "pass", "group": "pass"}),
    (TenantSpec("synth-other-taxonomy", TAXONOMY_B, 700, seed=15),
     {"category": "pass, only its own labels", "priority": "pass, only its own labels",
      "group": "pass, only its own labels"}),
    (TenantSpec("synth-missing-labels", TAXONOMY_A, 600, seed=16, missing_category=0.9),
     {"category": "skipped: about 60 labelled rows", "priority": "pass", "group": "pass"}),
]


def write_sheet(workbook: Workbook, title: str, columns: list[str], rows: list[dict[str, str]]) -> None:
    sheet = workbook.create_sheet(title=title[:31])
    sheet.append(columns)
    for row in rows:
        sheet.append([row[c] for c in columns])


def new_workbook() -> Workbook:
    workbook = Workbook()
    workbook.remove(workbook.active)
    return workbook


def label_counts(tickets: list[SyntheticTicket]) -> dict[str, dict[str, int]]:
    return {t: dict(Counter(x.row[t] for x in tickets)) for t in ("category", "priority", "group")}


def main() -> int:
    load_env_file(ROOT / ".env")
    out_dir = Path(require_env("AITC_DATA_DIR")) / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    tenants_wb, manifest = new_workbook(), []
    generated: dict[str, list[SyntheticTicket]] = {}
    for spec, expected in TENANTS:
        tickets = generate_tenant(spec)
        generated[spec.name] = tickets
        write_sheet(tenants_wb, spec.name, TENANT_COLUMNS, [t.row for t in tickets])
        tax = spec.taxonomy
        manifest.append({
            "tenant": spec.name, "is_synthetic": True, "rows": spec.n, "seed": spec.seed,
            "categories": list(tax.topics), "priorities": list(tax.priorities), "groups": list(tax.groups),
            "hidden_rule": "random labels, unrelated to text" if spec.random_labels else
                           "category from topic, priority from urgency wording, group from category routing",
            "label_noise": spec.label_noise, "missing_category": spec.missing_category,
            "expected_outcome_not_result": expected, "recorded_label_counts": label_counts(tickets),
        })
    tenants_wb.save(out_dir / "synthetic_tenants.xlsx")

    base_spec = TENANTS[0][0]
    sweep_wb = new_workbook()
    for noise in NOISE_LEVELS:
        noisy = with_label_noise(base_spec, noise)
        write_sheet(sweep_wb, noisy.name, TENANT_COLUMNS, [t.row for t in generate_tenant(noisy)])
    sweep_wb.save(out_dir / "synthetic_noise_sweep.xlsx")

    # Robustness tests use FRESH tickets (different seed) so they are not copies of training rows.
    # The templates are the same, so near-duplicates of training text are still possible.
    heldout_spec = dataclasses.replace(base_spec, name=f"{base_spec.name}-heldout", seed=base_spec.seed + 100)
    clean = generate_tenant(heldout_spec)
    tests_wb = new_workbook()
    pair_rows = counterfactual_pairs(heldout_spec, clean, VARIANT_COUNT)
    write_sheet(tests_wb, "counterfactual", list(pair_rows[0]), pair_rows)
    typo_rows = typo_variants(heldout_spec, clean, VARIANT_COUNT)
    write_sheet(tests_wb, "typos", list(typo_rows[0]), typo_rows)
    misleading_rows = misleading_variants(heldout_spec, clean, VARIANT_COUNT)
    write_sheet(tests_wb, "misleading", list(misleading_rows[0]), misleading_rows)
    tests_wb.save(out_dir / "synthetic_robustness_tests.xlsx")

    (out_dir / "synthetic_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for entry in manifest:
        print(entry["tenant"], entry["rows"], "rows")
    print(f"counterfactual rows: {len(pair_rows)}, typo rows: {len(typo_rows)}, misleading rows: {len(misleading_rows)}")
    print(f"written to: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
