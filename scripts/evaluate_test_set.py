"""Score the LIVE models on their held-out TEST sets, independently of training.

For each tenant and target it rebuilds the same clean + split as training (same seed and rules),
loads the model that `current.json` points to, scores it on the test rows only, and checks the
result against the scores stored at training time. A live model that was trained on different
data than the Excel file (for example after a failed retrain) is reported as STALE, not scored.

Usage (project root):
    $env:PYTHONPATH = "src"
    .venv\\Scripts\\python.exe scripts\\evaluate_test_set.py --input data\\synthetic\\synthetic_tenants.xlsx
    ... --detail synth-clean-large      # also print per-class scores, confusion matrix and confidence coverage
Environment variables (see .env.example): AITC_MODELS_DIR, AITC_TRAINING_CONFIG.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from aitc.data.loader import load_tenant_sheets
from aitc.data.split import TARGETS, clean_target, split_three
from aitc.envutil import load_env_file, require_env
from aitc.registry.store import current_version, load_version
from aitc.training.config import load_training_config
from aitc.training.evaluate import evaluate
from aitc.training.pipeline import _data_hash

ROOT = Path(__file__).resolve().parents[1]


def score_target(models_dir: Path, cfg, tenant: str, frame: pd.DataFrame, target: str) -> dict:
    version = current_version(models_dir, tenant, target)
    if version is None:
        return {"state": "no live model"}
    model, meta = load_version(models_dir, tenant, target, version)
    work, _ = clean_target(frame, target, cfg.min_examples_per_class, cfg.conflict_policy)
    if _data_hash(work, target) != meta["data_hash"]:
        return {"state": "STALE (live model trained on different data)", "version": version}
    train, val, test, _ = split_three(work, target, cfg.seed, cfg.train_share, cfg.validation_share)
    fit_labels = pd.concat([train, val])[target]
    fresh = evaluate(model, test, target, fit_labels, cfg.confidence_thresholds)
    stored = json.loads((models_dir / tenant / target / version / "metrics.json").read_text(encoding="utf-8"))
    same = abs(fresh["accuracy"] - stored["accuracy"]) < 1e-9 and abs(fresh["macro_f1"] - stored["macro_f1"]) < 1e-9
    return {"state": "scored", "version": version, "metrics": fresh, "matches_stored": same}


def print_detail(m: dict) -> None:
    print(f"    per class: {'class':18s} precision recall   f1  support")
    for c in m["per_class"]:
        print(f"               {c['class']:18s} {c['precision']:9.2f} {c['recall']:6.2f} {c['f1']:5.2f} {c['support']:7d}")
    labels = m["confusion_matrix"]["labels"]
    print("    confusion matrix (rows = true, columns = predicted):")
    print("               " + " ".join(f"{label[:8]:>8s}" for label in labels))
    for label, row in zip(labels, m["confusion_matrix"]["matrix"]):
        print(f"      {label[:8]:>8s} " + " ".join(f"{v:8d}" for v in row))
    print("    confidence coverage (share of tests at or above a threshold, and accuracy on that share):")
    for row in m["at_confidence"]:
        acc = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.2f}"
        print(f"               threshold {row['threshold']:.1f}: coverage {row['coverage']:.0%}, accuracy {acc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--tenants", nargs="*")
    parser.add_argument("--detail", nargs="*", default=[], help="tenants to print in full detail")
    args = parser.parse_args()

    load_env_file(ROOT / ".env")
    models_dir = Path(require_env("AITC_MODELS_DIR"))
    cfg = load_training_config(Path(require_env("AITC_TRAINING_CONFIG")))

    print(f"{'tenant':28s} {'target':9s} {'test':>5s} {'accuracy (95% range)':>24s} {'macroF1':>8s} {'wtdF1':>6s} {'base F1':>8s}  check")
    for tenant, frame in load_tenant_sheets(args.input, args.tenants).items():
        for target in TARGETS:
            r = score_target(models_dir, cfg, tenant, frame, target)
            if r["state"] != "scored":
                print(f"{tenant:28s} {target:9s} {r['state']}")
                continue
            m = r["metrics"]
            lo, hi = m["accuracy_ci95"]
            print(f"{tenant:28s} {target:9s} {m['n_test']:5d} {m['accuracy']:8.2f} ({lo:.2f} to {hi:.2f})  {m['macro_f1']:8.2f} "
                  f"{m['weighted_f1']:6.2f} {m['baseline_macro_f1']:8.2f}  {'matches training' if r['matches_stored'] else 'DIFFERS from training'}")
            if tenant in args.detail:
                print_detail(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
