"""Check a trained SYNTHETIC tenant against the robustness test sheets (test data only).

Usage (project root):
    $env:PYTHONPATH = "src"
    .venv\\Scripts\\python.exe scripts\\eval_robustness.py --tenant synth-clean-large

Reads <AITC_DATA_DIR>/synthetic/synthetic_robustness_tests.xlsx and predicts through the
same InferenceService the API will use. Reports numbers only; it never changes a model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from aitc.envutil import load_env_file, require_env
from aitc.inference.config import load_inference_config
from aitc.inference.service import InferenceService

ROOT = Path(__file__).resolve().parents[1]


def predict_labels(service: InferenceService, tenant: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Add predicted_category / predicted_priority columns."""
    rows = [service.predict(tenant, r.title, r.description).predictions for r in frame.itertuples()]
    out = frame.copy()
    out["predicted_category"] = [p["category"].label for p in rows]
    out["predicted_priority"] = [p["priority"].label for p in rows]
    return out


def accuracy_report(name: str, frame: pd.DataFrame) -> None:
    cat = (frame["predicted_category"] == frame["expected_category"]).mean()
    prio = (frame["predicted_priority"] == frame["expected_priority"]).mean()
    print(f"{name:28s} rows={len(frame):4d}  category accuracy={cat:.2f}  priority accuracy={prio:.2f}")


def pair_report(frame: pd.DataFrame) -> None:
    for kind in ("category", "priority"):
        sub = frame[frame["kind"] == kind]
        original = sub[sub["variant"] == "original"].set_index("pair_id")
        twin = sub[sub["variant"] == "counterfactual"].set_index("pair_id")
        column = f"predicted_{kind}"
        expected = f"expected_{kind}"
        both = ((original[column] == original[expected]) & (twin[column] == twin[expected])).mean()
        flipped = (original[column] != twin[column]).mean()
        print(f"counterfactual ({kind} changed)  pairs={len(original):4d}  both correct={both:.2f}  "
              f"prediction changed={flipped:.2f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tenant", required=True)
    args = parser.parse_args()
    load_env_file(ROOT / ".env")
    service = InferenceService(Path(require_env("AITC_MODELS_DIR")),
                               load_inference_config(Path(require_env("AITC_INFERENCE_CONFIG"))))
    path = Path(require_env("AITC_DATA_DIR")) / "synthetic" / "synthetic_robustness_tests.xlsx"
    sheets = pd.read_excel(path, sheet_name=None, dtype=str, keep_default_na=False)
    print(f"tenant: {args.tenant} (synthetic test data; not real accuracy)")
    for name in ("typos", "misleading"):
        accuracy_report(name, predict_labels(service, args.tenant, sheets[name]))
    pair_report(predict_labels(service, args.tenant, sheets["counterfactual"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
