"""FastAPI application: tenant-scoped predict, ticket create and list, plus the static ticket page.

Logs carry tenant ids, counts and timings only, never ticket text.
Start (project root):  uvicorn --factory aitc.api.app:from_env --app-dir src --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, Path as PathParam, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from aitc.api.schemas import CreateTicketRequest, PredictRequest
from aitc.data.split import TARGETS
from aitc.envutil import load_env_file, require_env
from aitc.inference.config import InferenceConfig, load_inference_config
from aitc.inference.service import InferenceService, UnknownTenantError
from aitc.tenants import TENANT_ID_PATTERN
from aitc.tickets.store import NewTicket, TicketStore

log = logging.getLogger("aitc.api")
ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
TenantId = Annotated[str, PathParam(pattern=TENANT_ID_PATTERN)]
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'self'",
}


class ApiError(Exception):
    """An expected error that becomes the standard error body."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _error(status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


def _clean(value: str | None) -> str | None:
    return (value or "").strip() or None


def _check_final_labels(final: dict[str, str | None], taxonomy: dict[str, list[str] | None]) -> None:
    for target in TARGETS:
        allowed, value = taxonomy[target], final[target]
        if value is None:
            continue
        if allowed is None:
            raise ApiError(422, "label_not_allowed", f"{target} has no model for this tenant, leave it empty")
        if value not in allowed:
            raise ApiError(422, "label_not_allowed", f"{target} must be one of this tenant's labels")


def create_app(models_dir: Path, tickets_dir: Path, inference_cfg: InferenceConfig) -> FastAPI:
    service = InferenceService(models_dir, inference_cfg)
    store = TicketStore(tickets_dir)
    app = FastAPI(title="Ticket classification POC")
    api = APIRouter(prefix="/api/v1")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/tenants")
    def list_tenants() -> dict[str, list[str]]:
        return {"tenants": service.tenants()}

    @api.get("/tenants/{tenant_id}/taxonomy")
    def taxonomy(tenant_id: TenantId) -> dict[str, Any]:
        return {"tenant_id": tenant_id, **service.describe(tenant_id)}

    @api.post("/tenants/{tenant_id}/predict")
    def predict(tenant_id: TenantId, body: PredictRequest) -> dict[str, Any]:
        result = asdict(service.predict(tenant_id, body.title, body.description))
        log.info("predict tenant=%s", tenant_id)
        return result

    @api.post("/tenants/{tenant_id}/tickets", status_code=201)
    def create_ticket(tenant_id: TenantId, body: CreateTicketRequest) -> dict[str, Any]:
        info = service.describe(tenant_id)
        final = {"category": _clean(body.category), "priority": _clean(body.priority), "group": _clean(body.group)}
        _check_final_labels(final, info["taxonomy"])
        snapshot = body.predictions_snapshot.model_dump()
        ticket = NewTicket(
            title=body.title.strip(), description=body.description.strip(), final=final,
            predicted={t: _clean(snapshot[t]) for t in TARGETS},
            confidence={t: body.confidences.get(t) for t in TARGETS},
            model_versions={t: body.model_versions.get(t) for t in TARGETS})
        saved = store.add(tenant_id, ticket)
        log.info("ticket created tenant=%s id=%s corrected=%s", tenant_id, saved["id"], saved["was_corrected"])
        return saved

    @api.get("/tenants/{tenant_id}/tickets")
    def list_tickets(tenant_id: TenantId, limit: Annotated[int, Query(ge=1, le=200)] = 50) -> dict[str, Any]:
        service.describe(tenant_id)  # unknown tenant -> 404, and never creates a store for it
        return {"tickets": store.list(tenant_id, limit)}

    @app.exception_handler(UnknownTenantError)
    async def unknown_tenant(_: Request, exc: UnknownTenantError) -> JSONResponse:
        return _error(404, "unknown_tenant", "Unknown tenant")

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Only field names and messages: pydantic's "input" would echo ticket text back.
        details = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in exc.errors()]
        return _error(422, "validation_error", "Invalid request", details)

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    app.include_router(api)
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def from_env() -> FastAPI:
    """Build the app from environment variables. Stops with a message naming any missing one."""
    load_env_file(ROOT / ".env")
    logging.basicConfig(level=require_env("AITC_LOG_LEVEL"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app(Path(require_env("AITC_MODELS_DIR")), Path(require_env("AITC_TICKETS_DIR")),
                      load_inference_config(Path(require_env("AITC_INFERENCE_CONFIG"))))
