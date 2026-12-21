"""Versioned, per-tenant model storage.

Layout:  <models_dir>/<tenant>/<target>/<version>/{model.joblib, metadata.json, metrics.json, gate.json}
         <models_dir>/<tenant>/<target>/current.json   (only moved when the gate passed)
Failed or skipped runs keep their reports but NO model file, and never touch current.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from aitc.tenants import tenant_dir

_VERSION = re.compile(r"^\d{8}T\d{9}Z-[0-9a-f]{7}$")


def new_version(data_hash: str) -> str:
    """UTC timestamp (to the millisecond) plus the first 7 characters of the data hash."""
    now = datetime.now(timezone.utc)
    return f"{now:%Y%m%dT%H%M%S}{now.microsecond // 1000:03d}Z-{data_hash[:7]}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def save_run(models_dir: Path, tenant_id: str, target: str, version: str, metadata: dict[str, Any],
             metrics: dict[str, Any], gate: dict[str, Any], model: Pipeline | None) -> Path:
    """Save one training run. Promotes it to current only if a model is given AND the gate passed."""
    run_dir = tenant_dir(models_dir, tenant_id) / target / version
    run_dir.mkdir(parents=True, exist_ok=False)
    if model is not None:
        model_path = run_dir / "model.joblib"
        joblib.dump(model, model_path)
        metadata = {**metadata, "model_sha256": _sha256(model_path)}
    _write_json(run_dir / "metadata.json", metadata)
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "gate.json", gate)
    if model is not None and gate["passed"]:
        pointer = run_dir.parent / "current.json"
        temp = run_dir.parent / "current.json.tmp"
        _write_json(temp, {"version": version, "promoted_at": datetime.now(timezone.utc).isoformat()})
        os.replace(temp, pointer)
    return run_dir


def current_version(models_dir: Path, tenant_id: str, target: str) -> str | None:
    """Version that `current.json` points at, or None when no model has passed the gate."""
    pointer = tenant_dir(models_dir, tenant_id) / target / "current.json"
    if not pointer.is_file():
        return None
    version = json.loads(pointer.read_text(encoding="utf-8"))["version"]
    if not _VERSION.fullmatch(version):
        raise ValueError(f"Invalid version in {pointer}")
    return str(version)


def withdraw_current(models_dir: Path, tenant_id: str, target: str) -> bool:
    """Stop serving this tenant's model for one target. Versions stay on disk, so a person can restore one.

    Returns True if a live model was withdrawn. Used when the live model no longer passes today's rules,
    so that a model trained on older data or older rules does not keep answering.
    """
    pointer = tenant_dir(models_dir, tenant_id) / target / "current.json"
    if not pointer.is_file():
        return False
    pointer.unlink()
    return True


def load_version(models_dir: Path, tenant_id: str, target: str, version: str) -> tuple[Pipeline, dict[str, Any]]:
    """Load one saved model after verifying its SHA-256 against the metadata."""
    if not _VERSION.fullmatch(version):
        raise ValueError(f"Invalid version: {version!r}")
    run_dir = tenant_dir(models_dir, tenant_id) / target / version
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    if _sha256(run_dir / "model.joblib") != metadata["model_sha256"]:
        raise ValueError(f"Model file hash mismatch for {tenant_id}/{target}/{version}")
    return joblib.load(run_dir / "model.joblib"), metadata


def load_current(models_dir: Path, tenant_id: str, target: str) -> tuple[Pipeline, dict[str, Any]] | None:
    """Load the promoted model of ONE tenant and target. None if there is none."""
    version = current_version(models_dir, tenant_id, target)
    return None if version is None else load_version(models_dir, tenant_id, target, version)
