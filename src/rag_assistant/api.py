"""HTTP API and web page: ask questions, search, and manage the indexed documents.

Run with `rag-assistant serve`. Interactive API documentation is served at /docs.
"""

# No `from __future__ import annotations` here: FastAPI reads the dependency annotations of the
# endpoints at runtime, and some of them refer to names local to create_app.
import hmac
import json
import logging
import math
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .config import Settings
from .observability import Metrics, configure_logging, request_id_var
from .ratelimit import RateLimiter
from .service import DocumentError, KnowledgeBase

log = logging.getLogger("rag_assistant.api")

WEB_DIR = Path(__file__).parent / "web"
MAX_QUESTION_CHARS = 1000
MAX_FILES_PER_UPLOAD = 20
JSON_BODY_LIMIT = 64 * 1024


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    k: int = Field(5, ge=1, le=20, description="number of passages to return")
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = False


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    k: int | None = Field(None, ge=1, le=10, description="passages to answer from")
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = False
    stream: bool = Field(False, description="stream server-sent events instead of one JSON reply")


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    vote: Literal["up", "down"]
    method: Literal["llm", "extractive", "none"] | None = None
    model: str | None = Field(None, max_length=200)


class _BodyTooLarge(Exception):
    pass


class BodySizeLimit:
    """Rejects request bodies over a size limit with 413, whether or not they declare a length."""

    def __init__(self, app, default_limit: int, limits: dict[str, int]):
        self.app = app
        self.default_limit = default_limit
        self.limits = limits

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.limits.get(scope["path"], self.default_limit)
        declared = dict(scope["headers"]).get(b"content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            await self._reject(send, limit)
            return

        received = 0
        started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not started:
                await self._reject(send, limit)

    @staticmethod
    async def _reject(send, limit: int) -> None:
        body = json.dumps({"detail": f"Request body is larger than {limit} bytes."}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _sse(event: dict[str, Any]) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None, kb: KnowledgeBase | None = None) -> FastAPI:
    """Build the app. Pass a ready KnowledgeBase (as tests do) or let startup open one."""
    settings = settings or Settings()
    settings.validate()
    configure_logging(settings.log_format, settings.log_level)
    metrics = Metrics()
    per_client = RateLimiter(settings.rate_limit_per_minute)
    overall = RateLimiter(
        settings.global_rate_limit_per_minute, burst=settings.global_rate_limit_per_minute
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.kb = kb if kb is not None else await run_in_threadpool(KnowledgeBase, settings)
        try:
            yield
        finally:
            app.state.kb.close()

    app = FastAPI(
        title="RAG Knowledge Assistant",
        version=__version__,
        description="Answers questions from your documents, with citations to the passages used.",
        lifespan=lifespan,
        redoc_url=None,
    )

    def get_kb(request: Request) -> KnowledgeBase:
        return request.app.state.kb

    KB = Annotated[KnowledgeBase, Depends(get_kb)]

    def client_ip(request: Request) -> str:
        for header in settings.client_ip_headers:
            if value := request.headers.get(header, "").strip():
                return value
        if settings.proxy_hops > 0:
            forwarded = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",")]
            forwarded = [p for p in forwarded if p]
            if forwarded:
                return forwarded[max(0, len(forwarded) - settings.proxy_hops)]
        return request.client.host if request.client else "unknown"

    def rate_limit(request: Request) -> None:
        for limiter, key, who in (
            (per_client, client_ip(request), "from your address"),
            (overall, "*", "to this server"),
        ):
            wait = limiter.acquire(key)
            if wait:
                metrics.inc("rag_rate_limited_total", "Requests refused by rate limiting.")
                raise HTTPException(
                    429,
                    detail=f"Too many requests {who}; try again in {math.ceil(wait)} s.",
                    headers={"Retry-After": str(math.ceil(wait))},
                )

    def require_admin(authorization: Annotated[str | None, Header()] = None) -> None:
        if not settings.admin_token:
            raise HTTPException(
                403, detail="Document changes are disabled: the server has no RAG_ADMIN_TOKEN."
            )
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            token.encode(), settings.admin_token.encode()
        ):
            raise HTTPException(
                401, detail="Missing or wrong admin token.", headers={"WWW-Authenticate": "Bearer"}
            )

    def check_rerank(rerank: bool) -> None:
        if rerank and not settings.allow_rerank:
            raise HTTPException(400, detail="Reranking is turned off on this server.")

    # ---- middleware ------------------------------------------------------------------------

    csp = (
        "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
        f"connect-src 'self'; frame-ancestors {settings.frame_ancestors}; base-uri 'none'; "
        "form-action 'self'; object-src 'none'"
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex[:16]
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            metrics.inc(
                "rag_http_requests_total",
                "HTTP requests by route and status.",
                method=request.method,
                route=path,
                status=str(status),
            )
            metrics.observe(
                "rag_http_request_duration_seconds",
                "Time to the start of the response, by route.",
                elapsed,
                route=path,
            )
            if path not in ("/healthz", "/metrics"):
                log.info(
                    "%s %s %d %.0fms",
                    request.method,
                    request.url.path,
                    status,
                    elapsed * 1000,
                    extra={"status": status, "duration_ms": round(elapsed * 1000, 1)},
                )
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if not request.url.path.startswith(("/docs", "/openapi.json")):
            response.headers["Content-Security-Policy"] = csp
        return response

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )
    upload_limit = settings.max_upload_mb * 1024 * 1024 * MAX_FILES_PER_UPLOAD + 1024 * 1024
    app.add_middleware(
        BodySizeLimit, default_limit=JSON_BODY_LIMIT, limits={"/api/documents": upload_limit}
    )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            {"detail": "Internal server error.", "request_id": request_id_var.get()},
            status_code=500,
        )

    # ---- pages and health ------------------------------------------------------------------

    index_html = (
        (WEB_DIR / "index.html").read_text(encoding="utf-8").replace("{{version}}", __version__)
    )
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        return HTMLResponse(index_html, headers={"Cache-Control": "no-cache"})

    @app.get("/healthz", tags=["health"], summary="Liveness: the process is serving requests")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", tags=["health"], summary="Readiness: the index holds documents")
    def readyz(kb: KB) -> JSONResponse:
        ready = kb.ready
        return JSONResponse(
            {"status": "ready" if ready else "empty index", **kb.stats()},
            status_code=200 if ready else 503,
        )

    @app.get("/metrics", include_in_schema=False)
    def metrics_endpoint() -> PlainTextResponse:
        return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/api/info", tags=["info"], summary="What the server holds and how it answers")
    def info(kb: KB) -> dict[str, Any]:
        return {
            "version": __version__,
            "corpus": settings.corpus_name,
            "examples": list(settings.example_questions),
            "index": kb.stats(),
            "answers": {
                "method": "llm" if kb.llm else "extractive",
                "model": kb.llm.name if kb.llm else None,
                "passages": settings.answer_passages,
            },
            "uploads_enabled": bool(settings.admin_token),
            "rerank_enabled": settings.allow_rerank,
            "limits": {
                "question_chars": MAX_QUESTION_CHARS,
                "upload_mb": settings.max_upload_mb,
                "files_per_upload": MAX_FILES_PER_UPLOAD,
                "requests_per_minute": settings.rate_limit_per_minute,
            },
        }

    # ---- questions -------------------------------------------------------------------------

    @app.post(
        "/api/search",
        tags=["questions"],
        summary="Find the passages that best match a query",
        dependencies=[Depends(rate_limit)],
    )
    async def search(body: SearchRequest, kb: KB) -> dict[str, Any]:
        check_rerank(body.rerank)
        start = time.perf_counter()
        hits = await run_in_threadpool(kb.search, body.query, body.k, body.mode, body.rerank)
        return {
            "query": body.query,
            "mode": body.mode,
            "took_ms": round((time.perf_counter() - start) * 1000, 1),
            "results": [
                {"rank": rank, "score": round(hit.score, 6), **vars(hit.chunk)}
                for rank, hit in enumerate(hits, start=1)
            ],
        }

    @app.post(
        "/api/ask",
        tags=["questions"],
        summary="Answer a question from the documents, citing passages as [n]",
        dependencies=[Depends(rate_limit)],
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def ask(body: AskRequest, kb: KB):
        check_rerank(body.rerank)

        def count(answer: dict[str, Any]) -> None:
            metrics.inc("rag_answers_total", "Answers by method.", method=answer["method"])
            if answer.get("cached"):
                metrics.inc("rag_answer_cache_hits_total", "Answers served from the cache.")

        if not body.stream:
            answer = await run_in_threadpool(
                kb.answer, body.question, body.k, body.mode, body.rerank
            )
            count(answer)
            return answer

        def events() -> Iterator[str]:
            try:
                for event in kb.ask(body.question, body.k, body.mode, body.rerank):
                    if event["type"] == "done":
                        count(event)
                    yield _sse(event)
            except Exception:
                log.exception("answer stream failed")
                yield _sse({"type": "error", "detail": "Answering failed. Please try again."})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post(
        "/api/feedback",
        tags=["questions"],
        summary="Rate an answer (counted in /metrics and logged with the question)",
        status_code=204,
        dependencies=[Depends(rate_limit)],
    )
    def feedback(body: FeedbackRequest) -> Response:
        metrics.inc("rag_feedback_total", "Answer ratings from visitors.", vote=body.vote)
        log.info(
            "answer rated %s",
            body.vote,
            extra={
                "vote": body.vote,
                "question": body.question[:300],
                "method": body.method,
                "model": body.model,
            },
        )
        return Response(status_code=204)

    # ---- documents ---------------------------------------------------------------------------

    @app.get("/api/documents", tags=["documents"], summary="List indexed documents")
    def list_documents(
        kb: KB,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        q: Annotated[str | None, Query(max_length=200)] = None,
    ) -> dict[str, Any]:
        total, items = kb.list_documents(offset, limit, q)
        return {"total": total, "offset": offset, "limit": limit, "documents": items}

    @app.post(
        "/api/documents",
        tags=["documents"],
        summary="Upload .txt, .md or .pdf files and index them (admin token required)",
        status_code=201,
        dependencies=[Depends(require_admin)],
    )
    async def upload_documents(
        kb: KB, files: Annotated[list[UploadFile], File(description="files to index")]
    ) -> dict[str, Any]:
        if len(files) > MAX_FILES_PER_UPLOAD:
            raise HTTPException(400, detail=f"Send at most {MAX_FILES_PER_UPLOAD} files at once.")
        max_bytes = settings.max_upload_mb * 1024 * 1024
        docs, errors = [], []
        for upload in files:
            name = upload.filename or "document"
            data = await upload.read(max_bytes + 1)
            if len(data) > max_bytes:
                errors.append(f"{name}: larger than {settings.max_upload_mb} MB")
                continue
            try:
                docs.append(await run_in_threadpool(kb.parse_upload, name, data))
            except DocumentError as exc:
                errors.append(str(exc))
        if not docs:
            raise HTTPException(
                400, detail={"message": "Nothing could be indexed.", "errors": errors}
            )
        added = await run_in_threadpool(kb.add_documents, docs)
        log.info("indexed %d uploaded documents", len(added))
        return {"added": added, "errors": errors}

    @app.delete(
        "/api/documents/{doc_id:path}",
        tags=["documents"],
        summary="Remove a document from the index (admin token required)",
        dependencies=[Depends(require_admin)],
    )
    async def delete_document(doc_id: str, kb: KB) -> dict[str, Any]:
        if not await run_in_threadpool(kb.delete_document, doc_id):
            raise HTTPException(404, detail=f"No document with id {doc_id!r}.")
        return {"deleted": doc_id}

    return app
