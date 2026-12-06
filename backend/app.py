import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from classes.communication_guardrails import CommunicationGuardrails
from classes.config_manager import ConfigManager
from classes.database_manager import DatabaseManager
from classes.fallback_copilot import FallbackHeuristicCopilot
from classes.gemini_orchestrator import GeminiOrchestrator
from classes.language_validator import SixLanguageValidator
from classes.policy_manager import PolicyManager
from classes.ticket_notifier import TicketAndNotificationService

BASE_DIR = Path(__file__).resolve().parent.parent
cfg_mgr = ConfigManager()
cfg = cfg_mgr.config
DEMO_MODE = os.getenv("MAASH_DEMO_MODE", "false").lower() == "true"

db_mgr = DatabaseManager(
    db_path=str(BASE_DIR / "data" / "maash.db"),
    csv_path=str(BASE_DIR / "data" / "mock_orders_export.csv"),
)
db_mgr.seed_data(order_count=cfg.mock_order_count, days_window=cfg.mock_order_window_days)

policy_mgr = PolicyManager(json_path=str(BASE_DIR / "data" / "policies_faqs.json"))
lang_validator = SixLanguageValidator()
fallback_copilot = FallbackHeuristicCopilot()
guardrails = CommunicationGuardrails()
ticket_service = TicketAndNotificationService(
    db=db_mgr,
    support_cc_email=cfg.support_cc_email,
    tickets_json_path=str(BASE_DIR / "data" / "tickets.json"),
    smtp_host="" if DEMO_MODE else cfg.smtp_host,
    smtp_port=cfg.smtp_port,
    smtp_username="" if DEMO_MODE else cfg.smtp_username,
    smtp_password="" if DEMO_MODE else cfg.smtp_password,
    smtp_from=cfg.smtp_from,
    smtp_use_tls=cfg.smtp_use_tls,
)
orchestrator = GeminiOrchestrator(
    cfg=cfg,
    db=db_mgr,
    policies=policy_mgr,
    fallback=fallback_copilot,
    tickets=ticket_service,
    guardrails=guardrails,
)

LOCAL_CORS_ORIGINS = ["http://127.0.0.1:16662", "http://localhost:16662"]
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("MAASH_CORS_ORIGINS", ",".join(LOCAL_CORS_ORIGINS)).split(",")
    if origin.strip()
]

app = FastAPI(
    title="MAASH Audio Agent API",
    version="3.2.0",
    docs_url=None if DEMO_MODE else "/docs",
    redoc_url=None if DEMO_MODE else "/redoc",
    openapi_url=None if DEMO_MODE else "/openapi.json",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Lightweight per-process guard for the public demo. Configure through env vars
# if the judging traffic requires a different limit. Render free services run
# one instance, so this is a cost-control guard rather than durable auth.
_TURN_LIMIT_PER_MINUTE = max(1, int(os.getenv("MAASH_TURN_LIMIT_PER_MINUTE", "8")))
_TURN_LIMIT_PER_HOUR = max(1, int(os.getenv("MAASH_TURN_LIMIT_PER_HOUR", "40")))
_APPROVAL_LIMIT_PER_MINUTE = max(1, int(os.getenv("MAASH_APPROVAL_LIMIT_PER_MINUTE", "4")))
_APPROVAL_LIMIT_PER_HOUR = max(1, int(os.getenv("MAASH_APPROVAL_LIMIT_PER_HOUR", "20")))
_turn_requests = defaultdict(deque)
_turn_requests_lock = threading.Lock()


@app.middleware("http")
async def limit_public_gemini_requests(request, call_next):
    limits = {
        "/api/copilot/turn": (_TURN_LIMIT_PER_MINUTE, _TURN_LIMIT_PER_HOUR),
        "/api/tickets/approve": (_APPROVAL_LIMIT_PER_MINUTE, _APPROVAL_LIMIT_PER_HOUR),
    }
    if request.method == "POST" and request.url.path in limits:
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        per_minute, per_hour = limits[request.url.path]
        key = f"{request.url.path}:{client_ip}"
        with _turn_requests_lock:
            requests = _turn_requests[key]
            while requests and now - requests[0] >= 3600:
                requests.popleft()
            recent_minute = sum(1 for stamp in requests if now - stamp < 60)
            if recent_minute >= per_minute or len(requests) >= per_hour:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Demo request limit reached. Please try again later."},
                    headers={"Retry-After": "60"},
                )
            requests.append(now)
    return await call_next(request)


class TurnRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=2000)
    customer_email: str = Field(default="aarav.sharma@example.com", max_length=254)
    model_override: Optional[str] = Field(default=None, max_length=100)
    use_live_translate: bool = False
    preferred_language: Optional[str] = None


class SqlRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=4000)
    mode: Literal["DDL", "DML", "TCL"] = "DML"
    approved_preview: bool = True


class TicketApprovalRequest(BaseModel):
    approved_by_user: str = Field(min_length=1, max_length=100)
    customer_email: str = Field(min_length=3, max_length=254)
    intent: str = Field(min_length=1, max_length=100)
    summary: str = Field(min_length=1, max_length=2000)
    order_id: Optional[str] = Field(default=None, max_length=64)


@app.get("/", include_in_schema=False)
@app.get("/home", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "frontend" / "index.html", media_type="text/html")


@app.get("/health")
def health():
    # Keep health output intentionally small; do not disclose project IDs,
    # model configuration, database paths, or demo data counts.
    return {"status": "ok", "project": "MAASH"}


@app.get("/api/languages/validate")
def validate_languages(model: str = "gemini-4-live-translate"):
    return lang_validator.validate_model_and_languages(model_name=model)


@app.post("/api/copilot/turn")
def copilot_turn(req: TurnRequest):
    allowed_models = {cfg.primary_model, cfg.live_voice_model, cfg.live_translate_model}
    if req.model_override and req.model_override not in allowed_models:
        raise HTTPException(status_code=400, detail="Requested model is not enabled for this demo.")
    return orchestrator.run_turn(
        transcript=req.transcript,
        customer_email=req.customer_email,
        model_override=req.model_override,
        use_live_translate_hint=req.use_live_translate,
        preferred_language=req.preferred_language,
    )


@app.get("/api/orders/download-csv")
def download_orders_csv():
    csv_file = Path(db_mgr.sync_csv_from_db())
    return FileResponse(path=csv_file, filename="mock_orders_export.csv", media_type="text/csv")


@app.get("/api/users")
def get_users():
    return {"users": db_mgr.list_users()}


@app.get("/api/policies/html", response_class=HTMLResponse)
def get_policies_html():
    return policy_mgr.render_html()


@app.post("/api/db/preview")
def preview_sql(req: SqlRequest):
    if DEMO_MODE:
        raise HTTPException(status_code=403, detail="The database console is disabled in the hosted demo.")
    return db_mgr.preview_sql_action(req.sql)


@app.post("/api/db/execute")
def execute_sql(req: SqlRequest):
    if DEMO_MODE:
        raise HTTPException(status_code=403, detail="Database writes are disabled in the hosted demo.")
    try:
        return db_mgr.execute_sql_statement(
            sql=req.sql,
            mode=req.mode,
            approved_preview=req.approved_preview,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tickets/approve")
def approve_ticket(req: TicketApprovalRequest):
    return ticket_service.approve_and_create_ticket(
        approved_by_user=req.approved_by_user,
        customer_email=req.customer_email,
        intent=req.intent,
        summary=req.summary,
        order_id=req.order_id,
    )


@app.get("/api/tickets")
def list_tickets():
    return {"tickets": db_mgr.list_tickets()}


@app.post("/api/tickets/cancel")
async def cancel_ticket_draft(payload: dict = None):
    try:
        if hasattr(orchestrator, "_pending_ticket_draft"):
            orchestrator._pending_ticket_draft = None
        if hasattr(orchestrator, "_awaiting_ticket_approval"):
            orchestrator._awaiting_ticket_approval = False
        if hasattr(orchestrator, "_pending_ticket_summary"):
            orchestrator._pending_ticket_summary = None
    except Exception:
        pass
    return {"status": "cancelled", "message": "Support ticket draft cancelled."}
