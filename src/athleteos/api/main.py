"""HTTP API + web UI.

Run:  uvicorn athleteos.api.main:app --port 8000
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from athleteos.config import get_settings
from athleteos.log import get_logger
from athleteos.runtime import Runtime, get_runtime
from athleteos.telemetry import Telemetry

log = get_logger("api")
settings = get_settings()
WEB_DIR = files("athleteos") / "web"

EXAMPLES = [
    "List all Australian bowlers",
    "Who is Neeraj Chopra?",
    "Which Indian Olympians won medals at Paris 2024?",
    "How many wrestlers are there and who has won the most medals?",
    "Compare Sachin Tendulkar and Brian Lara",
    "Which cricketers from India are still active?",
    "Which leg spinner took 700 Test wickets?",
    "Which state has produced the most Olympic medalists?",
]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class RateLimiter:
    """Sliding-window limiter per client key (in-memory; use Redis when running several replicas)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


class AnswerCache:
    """Small TTL cache keyed by the normalized question. Example questions get clicked a lot;
    serving them from cache saves provider quota and makes them instant."""

    def __init__(self, ttl_s: float, max_items: int = 256):
        self.ttl_s = ttl_s
        self.max_items = max_items
        self._items: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(question: str) -> str:
        return " ".join(question.lower().split()).rstrip("?.! ")

    def get(self, question: str) -> dict[str, Any] | None:
        with self._lock:
            hit = self._items.get(self.key(question))
            if hit and time.monotonic() - hit[0] < self.ttl_s:
                return hit[1]
            return None

    def put(self, question: str, value: dict[str, Any]) -> None:
        with self._lock:
            if len(self._items) >= self.max_items:
                self._items.pop(next(iter(self._items)))
            self._items[self.key(question)] = (time.monotonic(), value)


state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    import anyio

    state["telemetry"] = Telemetry(settings)
    state["limiter"] = RateLimiter(settings.rate_limit_per_minute)
    state["cache"] = AnswerCache(settings.answer_cache_ttl_s)
    state["runtime"] = await anyio.to_thread.run_sync(get_runtime)  # builds index on first boot
    log.info("api ready", extra={"data": state["runtime"].counts})
    yield
    state["telemetry"].flush()
    state["runtime"].index.close()


app = FastAPI(title="AthleteOS", version="0.1.0", lifespan=lifespan)
if settings.cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error", extra={"data": {"path": request.url.path}})
    return JSONResponse(status_code=500, content={"detail": "Something went wrong. Please try again."})


def runtime() -> Runtime:
    rt = state.get("runtime")
    if rt is None:
        raise HTTPException(503, "Starting up, please retry in a few seconds.")
    return rt


def client_key(request: Request) -> str:
    if settings.trust_proxy:
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.post("/api/ask")
def ask(body: AskRequest, request: Request, rt: Runtime = Depends(runtime)) -> dict[str, Any]:
    if not state["limiter"].allow(client_key(request)):
        raise HTTPException(429, f"Rate limit: {settings.rate_limit_per_minute} questions per minute.")
    request_id = uuid.uuid4().hex[:12]
    cached = state["cache"].get(body.question)
    if cached is not None:
        return {**cached, "request_id": request_id, "cached": True, "latency_s": 0.0, "cost_usd": 0.0}
    result = rt.agent.ask(body.question)
    state["telemetry"].record(result, request_id)
    data = result.to_dict()
    data.pop("llm_calls", None)
    if result.route != "error":  # never cache provider failures
        state["cache"].put(body.question, data)
    return {**data, "request_id": request_id, "cached": False}


@app.get("/api/health")
def health() -> dict[str, Any]:
    rt = state.get("runtime")
    return {
        "status": "ok" if rt else "starting",
        "data": rt.counts if rt else None,
        "fingerprint": rt.fingerprint if rt else None,
        "provider": settings.active_provider,
        "models": {"answer": settings.answer_model, "fast": settings.fast_model,
                   "guard": settings.guard_model or "router flag"},
        "llm_configured": bool(settings.api_key),
    }


@app.get("/api/stats")
def stats() -> dict[str, Any]:
    return state["telemetry"].stats()


@app.get("/api/examples")
def examples() -> list[str]:
    return EXAMPLES


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
