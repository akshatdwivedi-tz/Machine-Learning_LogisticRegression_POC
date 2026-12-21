"""Build an HTML report of the LIVE models' scores on their held-out TEST sets.

Scores each tenant and target the same way as scripts/evaluate_test_set.py (rebuilds the training split,
scores only the test rows), then writes <AITC_DATA_DIR>/test_set_report.html. No network, no libraries.

Usage (project root):
    $env:PYTHONPATH = "src"
    .venv\\Scripts\\python.exe scripts\\make_test_set_report.py --input data\\synthetic\\synthetic_tenants.xlsx data\\synthetic\\synthetic_noise_sweep.xlsx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aitc.data.loader import load_tenant_sheets
from aitc.data.split import TARGETS
from aitc.envutil import load_env_file, require_env
from aitc.training.config import load_training_config
from evaluate_test_set import score_target  # same folder: scripts/

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("test_set_report_template.html")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, nargs="+")
    args = parser.parse_args()

    load_env_file(ROOT / ".env")
    models_dir = Path(require_env("AITC_MODELS_DIR"))
    cfg = load_training_config(Path(require_env("AITC_TRAINING_CONFIG")))

    runs, unscored = [], []
    for workbook in args.input:
        for tenant, frame in load_tenant_sheets(workbook, None).items():
            for target in TARGETS:
                r = score_target(models_dir, cfg, tenant, frame, target)
                if r["state"] != "scored":
                    unscored.append({"tenant": tenant, "target": target, "state": r["state"]})
                    continue
                m = r["metrics"]
                runs.append({"tenant": tenant, "target": target, "version": r["version"], "n_test": m["n_test"],
                             "accuracy": m["accuracy"], "ci": m["accuracy_ci95"], "macro_f1": m["macro_f1"],
                             "weighted_f1": m["weighted_f1"], "baseline_accuracy": m["baseline_accuracy"],
                             "baseline_macro_f1": m["baseline_macro_f1"], "baseline_class": m["baseline_majority_class"],
                             "per_class": m["per_class"], "confusion": m["confusion_matrix"],
                             "at_confidence": m["at_confidence"], "matches_training": r["matches_stored"]})
    out = Path(require_env("AITC_DATA_DIR")) / "test_set_report.html"
    payload = json.dumps({"runs": runs, "unscored": unscored}).replace("<", "\\u003c")  # keeps data from closing the script tag
    out.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", payload), encoding="utf-8")
    print(f"scored: {len(runs)}  not scored: {len(unscored)}  written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
