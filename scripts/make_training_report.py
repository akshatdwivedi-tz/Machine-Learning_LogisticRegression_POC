"""Build a self-contained HTML report with graphs from the saved training runs.

Reads the latest run of every tenant and target under AITC_MODELS_DIR and writes
<AITC_DATA_DIR>/training_report.html. No network, no libraries: the page draws its
own SVG charts from the embedded data. Local file only; ticket text is never read.

Usage (project root):
    $env:PYTHONPATH = "src"; .venv\\Scripts\\python.exe scripts\\make_training_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from aitc.data.split import TARGETS
from aitc.envutil import load_env_file, require_env
from aitc.tenants import validate_tenant_id

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("training_report_template.html")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def collect_runs(models_dir: Path) -> list[dict[str, Any]]:
    """Latest run per tenant and target, with its metrics and gate result."""
    runs: list[dict[str, Any]] = []
    for tenant_path in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        try:
            tenant = validate_tenant_id(tenant_path.name)
        except ValueError:
            continue
        for target in TARGETS:
            versions = sorted((tenant_path / target).glob("2*")) if (tenant_path / target).is_dir() else []
            if not versions:
                continue
            run_dir = versions[-1]
            meta, metrics, gate = (_read(run_dir / f) for f in ("metadata.json", "metrics.json", "gate.json"))
            status = "passed" if gate["passed"] else ("skipped" if not gate["checks"] else "failed")
            runs.append({
                "tenant": tenant, "target": target, "version": run_dir.name, "status": status,
                "reasons": gate["reasons"], "is_synthetic": meta["is_synthetic"], "rows": meta["rows"],
                "clean": meta["clean"], "classes": meta["classes"], "best_c": meta["best_c"],
                "c_scores": meta["c_scores"], "gate_rules": gate["rules"], "metrics": metrics or None,
            })
    return runs


def main() -> int:
    load_env_file(ROOT / ".env")
    models_dir = Path(require_env("AITC_MODELS_DIR"))
    out = Path(require_env("AITC_DATA_DIR")) / "training_report.html"
    runs = collect_runs(models_dir)
    payload = json.dumps({"runs": runs}).replace("<", "\\u003c")  # keeps the data from closing the script tag
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload), encoding="utf-8")
    print(f"runs: {len(runs)}  written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
