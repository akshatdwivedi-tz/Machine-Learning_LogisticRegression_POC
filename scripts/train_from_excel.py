"""Train the three models of every tenant found in an Excel workbook (one sheet per tenant).

Usage (project root):
    $env:PYTHONPATH = "src"
    .venv\\Scripts\\python.exe scripts\\train_from_excel.py --input data\\synthetic\\synthetic_tenants.xlsx ^
        --manifest data\\synthetic\\synthetic_manifest.json --report data\\training_report.xlsx

--manifest is optional and only for SYNTHETIC data: it compares each result with the expected outcome.
Environment variables (see .env.example): AITC_MODELS_DIR, AITC_TRAINING_CONFIG.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from openpyxl import Workbook

from aitc.data.loader import load_tenant_sheets
from aitc.envutil import load_env_file, require_env
from aitc.registry.store import withdraw_current
from aitc.training.config import load_training_config
from aitc.training.pipeline import TargetResult, train_tenant

ROOT = Path(__file__).resolve().parents[1]


def matches(expectation: str, status: str) -> str:
    """Compare a status with the manifest's expected outcome text."""
    if expectation.startswith("pass"):
        return "yes" if status == "passed" else "NO"
    if expectation.startswith("skipped"):
        return "yes" if status == "skipped" else "NO"
    if expectation.startswith("fail"):
        return "yes" if status in ("failed", "skipped") else "NO"
    return "manual" if expectation else ""


def result_row(r: TargetResult, expectation: str) -> list[object]:
    m = r.metrics
    ci = m.get("accuracy_ci95", ["", ""])
    return [r.tenant_id, r.target, r.status, r.clean.rows_out if r.clean else 0, r.n_train + r.n_val, r.n_test,
            len(r.classes), m.get("accuracy", ""), ci[0], ci[1], m.get("baseline_accuracy", ""),
            m.get("macro_f1", ""), m.get("baseline_macro_f1", ""), m.get("weighted_f1", ""),
            r.best_c or "", r.version or "", expectation, matches(expectation, r.status), "; ".join(r.reasons)]


def write_report(path: Path, results: list[TargetResult], expectations: dict[tuple[str, str], str]) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Results"
    sheet.append(["tenant", "target", "status", "rows_after_cleaning", "rows_fit", "rows_test", "classes", "accuracy",
                  "acc_ci_low", "acc_ci_high", "baseline_accuracy", "macro_f1", "baseline_macro_f1", "weighted_f1",
                  "best_C", "version", "expected (synthetic only)", "matches_expected", "why not passed"])
    for r in results:
        sheet.append(result_row(r, expectations.get((r.tenant_id, r.target), "")))
    per_class = workbook.create_sheet("PerClass")
    per_class.append(["tenant", "target", "class", "precision", "recall", "f1", "support"])
    for r in results:
        for c in r.metrics.get("per_class", []):
            per_class.append([r.tenant_id, r.target, c["class"], c["precision"], c["recall"], c["f1"], c["support"]])
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--tenants", nargs="*")
    parser.add_argument("--withdraw-failed", action="store_true",
                        help="stop serving a target whose new run did not pass (default: keep the older live model)")
    args = parser.parse_args()

    load_env_file(ROOT / ".env")
    models_dir = Path(require_env("AITC_MODELS_DIR"))
    cfg = load_training_config(Path(require_env("AITC_TRAINING_CONFIG")))
    expectations: dict[tuple[str, str], str] = {}
    if args.manifest:
        for entry in json.loads(args.manifest.read_text(encoding="utf-8")):
            for target, text in entry["expected_outcome_not_result"].items():
                expectations[(entry["tenant"], target)] = text

    results: list[TargetResult] = []
    for tenant_id, frame in load_tenant_sheets(args.input, args.tenants).items():
        tenant_results = train_tenant(tenant_id, frame, cfg, models_dir)
        results.extend(tenant_results)
        for r in tenant_results:
            withdrawn = args.withdraw_failed and r.status != "passed" and withdraw_current(models_dir, tenant_id, r.target)
            m = r.metrics
            score = f"acc {m['accuracy']:.2f} macroF1 {m['macro_f1']:.2f} (baseline {m['baseline_macro_f1']:.2f})" if m else ""
            print(f"{tenant_id:28s} {r.target:9s} {r.status:8s} {score} {'; '.join(r.reasons)}"
                  f"{'  [older live model withdrawn]' if withdrawn else ''}")
    if args.report:
        write_report(args.report, results, expectations)
        print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
