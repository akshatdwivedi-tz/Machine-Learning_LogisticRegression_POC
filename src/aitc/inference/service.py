"""Tenant-scoped inference.

A request names ONE tenant. Models are looked up only under that tenant's folder,
the cache key includes the tenant, and nothing is shared between tenants.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.pipeline import Pipeline

from aitc.data.split import TARGETS
from aitc.data.text import ticket_text
from aitc.inference.config import InferenceConfig
from aitc.registry.store import current_version, load_version
from aitc.tenants import tenant_dir, validate_tenant_id


class UnknownTenantError(LookupError):
    """The tenant has no model folder."""


@dataclass(frozen=True)
class TargetPrediction:
    target: str
    label: str | None
    confidence: float | None
    status: str  # "ok", "low_confidence" or "no_model"
    model_version: str | None
    top_k: list[dict[str, Any]]


@dataclass(frozen=True)
class TicketPrediction:
    tenant_id: str
    is_synthetic: bool
    predictions: dict[str, TargetPrediction]


class InferenceService:
    """Loads each tenant's current models (hash-checked) and predicts category, priority and group."""

    def __init__(self, models_dir: Path, cfg: InferenceConfig) -> None:
        self._dir = models_dir
        self._cfg = cfg
        self._cache: OrderedDict[tuple[str, str, str], tuple[Pipeline, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def tenants(self) -> list[str]:
        """Tenants that have a model folder."""
        names = (p.name for p in self._dir.iterdir() if p.is_dir()) if self._dir.is_dir() else ()
        valid = []
        for name in names:
            try:
                valid.append(validate_tenant_id(name))
            except ValueError:
                continue
        return sorted(valid)

    def _require_tenant(self, tenant_id: str) -> None:
        validate_tenant_id(tenant_id)
        if not tenant_dir(self._dir, tenant_id).is_dir():
            raise UnknownTenantError(tenant_id)

    def _model(self, tenant_id: str, target: str) -> tuple[Pipeline, dict[str, Any]] | None:
        version = current_version(self._dir, tenant_id, target)
        if version is None:
            return None
        key = (tenant_id, target, version)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        loaded = load_version(self._dir, tenant_id, target, version)
        with self._lock:
            self._cache[key] = loaded
            while len(self._cache) > self._cfg.cache_size:
                self._cache.popitem(last=False)
        return loaded

    def describe(self, tenant_id: str) -> dict[str, Any]:
        """Labels the tenant's current models can output per target (None = no model) and the synthetic flag."""
        self._require_tenant(tenant_id)
        taxonomy: dict[str, list[str] | None] = {}
        synthetic = False
        for target in TARGETS:
            loaded = self._model(tenant_id, target)
            taxonomy[target] = None if loaded is None else [str(c) for c in loaded[0].classes_]
            synthetic = synthetic or (loaded is not None and bool(loaded[1].get("is_synthetic")))
        return {"taxonomy": taxonomy, "is_synthetic": synthetic}

    def taxonomy(self, tenant_id: str) -> dict[str, list[str] | None]:
        """Just the labels part of `describe`."""
        taxonomy: dict[str, list[str] | None] = self.describe(tenant_id)["taxonomy"]
        return taxonomy

    def predict(self, tenant_id: str, title: str, description: str) -> TicketPrediction:
        """Predict all three targets for one ticket of one tenant."""
        self._require_tenant(tenant_id)
        if not title.strip() and not description.strip():
            raise ValueError("A ticket needs a title or a description")
        text = ticket_text(title, description)
        predictions: dict[str, TargetPrediction] = {}
        synthetic = False
        for target in TARGETS:
            loaded = self._model(tenant_id, target)
            if loaded is None:
                predictions[target] = TargetPrediction(target, None, None, "no_model", None, [])
                continue
            model, metadata = loaded
            synthetic = synthetic or bool(metadata.get("is_synthetic"))
            probs = model.predict_proba([text])[0]
            order = probs.argsort()[::-1][: self._cfg.top_k]
            top = [{"label": str(model.classes_[i]), "score": float(probs[i])} for i in order]
            confidence = top[0]["score"]
            status = "ok" if confidence >= self._cfg.low_confidence_threshold else "low_confidence"
            predictions[target] = TargetPrediction(target, top[0]["label"], confidence, status,
                                                   metadata["version"], top)
        return TicketPrediction(tenant_id, synthetic, predictions)
