"""FastAPI surface for NexusRAG."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from nexusrag import __version__
from nexusrag.auth import create_token, decode_token
from nexusrag.config import get_settings
from nexusrag.evaluation.runner import AblationRunner, default_grid, load_report, run_quick
from nexusrag.models import (
    Answer,
    EvaluationReport,
    QueryRequest,
    Role,
    SecurityReport,
    TokenRequest,
    TokenResponse,
)
from nexusrag.rbac import AccessPolicy
from nexusrag.service import get_service

log = logging.getLogger(__name__)
settings = get_settings()

EVAL_STATE: dict = {"running": False, "progress": "", "started_at": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("building index at startup")
    get_service().ensure_index()
    yield


app = FastAPI(title="NexusRAG", version=__version__, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def current_user(authorization: str | None = Header(default=None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    try:
        return decode_token(authorization.split(" ", 1)[1].strip(), settings)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict:
    service = get_service()
    return {
        "status": "ok",
        "version": __version__,
        "indexed": service.bundle.retriever is not None,
        "documents": len(service.bundle.documents),
        "chunks": len(service.bundle.chunks),
    }


@app.get("/system")
def system() -> dict:
    return {
        "info": get_service().system_info(),
        "thresholds": {
            "confidence": settings.confidence_threshold,
            "faithfulness": settings.faithfulness_threshold,
        },
        "eval": EVAL_STATE,
    }


@app.post("/auth/token", response_model=TokenResponse)
def login(request: TokenRequest) -> TokenResponse:
    user = get_service().users.authenticate(request.username, request.password)
    if user is None:
        raise HTTPException(status_code=401, detail="invalid credentials")
    token, expires_in = create_token(user, settings)
    return TokenResponse(
        access_token=token, role=user.role, username=user.username, expires_in=expires_in
    )


@app.get("/me")
def me(user: dict = Depends(current_user)) -> dict:
    store = get_service().users
    record = store.get(user["sub"])
    return {
        "username": user["sub"],
        "role": user["role"],
        "display_name": record.display_name if record else user["sub"],
    }


@app.get("/documents")
def documents(user: dict = Depends(current_user)) -> list[dict]:
    role = Role(user["role"])
    return [
        {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "department": doc.department.value,
            "classification": doc.classification.value,
            "doc_date": doc.doc_date.isoformat() if doc.doc_date else None,
            "pages": doc.pages,
            "ocr_used": doc.ocr_used,
            "source_type": doc.source_type,
            "chars": len(doc.text),
            "allowed_roles": [r.value for r in doc.allowed_roles],
        }
        for doc in get_service().documents_for(role)
    ]


@app.get("/documents/{doc_id}/chunks")
def document_chunks(
    doc_id: str,
    limit: int = Query(default=5, ge=1, le=50),
    user: dict = Depends(current_user),
) -> list[dict]:
    role = Role(user["role"])
    chunks = get_service().chunks_for_document(doc_id, role)
    if not chunks:
        raise HTTPException(status_code=404, detail="document not found for this role")
    return [
        {
            "chunk_id": c.chunk_id,
            "page": c.page,
            "text": c.text,
            "chars": len(c.text),
            "classification": c.classification.value,
            "strategy": c.strategy,
        }
        for c in chunks[:limit]
    ]


@app.get("/access/matrix")
def access_matrix(user: dict = Depends(current_user)) -> list[dict]:
    return AccessPolicy.summary()


@app.post("/query", response_model=Answer)
def query(request: QueryRequest, user: dict = Depends(current_user)) -> Answer:
    role = Role(user["role"])
    if request.role != role:
        raise HTTPException(status_code=403, detail="role mismatch: use the role bound to your token")
    return get_service().query(
        request.question, role, top_k=request.top_k, use_rewrite=request.use_rewrite
    )


@app.post("/query/stream")
def query_stream(request: QueryRequest, user: dict = Depends(current_user)) -> StreamingResponse:
    role = Role(user["role"])
    if request.role != role:
        raise HTTPException(status_code=403, detail="role mismatch: use the role bound to your token")
    events = get_service().stream(
        request.question, role, top_k=request.top_k, use_rewrite=request.use_rewrite
    )

    def encode() -> Iterator[str]:
        for event in events:
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(
        encode(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


@app.get("/eval/report", response_model=EvaluationReport)
def eval_report() -> EvaluationReport:
    report = load_report()
    if report is None:
        raise HTTPException(status_code=404, detail="no evaluation report yet; POST /eval/run")
    return report


@app.get("/eval/status")
def eval_status() -> dict:
    return EVAL_STATE


@app.post("/eval/run")
def eval_run(quick: bool = Query(default=True), user: dict = Depends(current_user)) -> dict:
    if Role(user["role"]) != Role.ADMIN:
        raise HTTPException(status_code=403, detail="admin role required to run evaluations")
    if EVAL_STATE["running"]:
        raise HTTPException(status_code=409, detail="evaluation already running")
    EVAL_STATE.update(running=True, progress="starting", started_at=datetime.now(UTC).isoformat(), error=None)

    def worker() -> None:
        try:
            def progress(done: int, total: int, label: str) -> None:
                EVAL_STATE["progress"] = f"{done}/{total} {label}"

            if quick:
                run_quick(settings, progress=progress)
            else:
                runner = AblationRunner(settings)
                runner.run(default_grid(), progress=progress)
            EVAL_STATE["progress"] = "done"
        except Exception as exc:  # pragma: no cover - background failure
            log.exception("evaluation failed")
            EVAL_STATE["error"] = str(exc)
        finally:
            EVAL_STATE["running"] = False

    threading.Thread(target=worker, daemon=True).start()
    return {"started": True, "quick": quick}


@app.post("/security/run", response_model=SecurityReport)
def security_run(user: dict = Depends(current_user)) -> SecurityReport:
    if Role(user["role"]) != Role.ADMIN:
        raise HTTPException(status_code=403, detail="admin role required")
    runner = AblationRunner(settings)
    production = runner.evaluate(default_grid()[17])  # recursive/512/hybrid/rerank
    report = runner.security_report(production)
    (settings.data_dir / "eval").mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "eval" / "security.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2)
    )
    return report


@app.get("/eval/detail")
def eval_detail(user: dict = Depends(current_user)) -> list[dict]:
    if Role(user["role"]) != Role.ADMIN:
        raise HTTPException(status_code=403, detail="admin role required: detail contains restricted text")
    path = settings.data_dir / "eval" / "detail.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no evaluation detail yet")
    return json.loads(path.read_text())


@app.get("/eval/testset")
def eval_testset(user: dict = Depends(current_user)) -> list[dict]:
    if Role(user["role"]) != Role.ADMIN:
        raise HTTPException(status_code=403, detail="admin role required: gold spans include restricted text")
    path = settings.data_dir / "eval" / "testset.jsonl"
    if not path.exists():
        raise HTTPException(status_code=404, detail="test set not built")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
