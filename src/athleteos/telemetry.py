"""Request telemetry: JSONL trace file, in-memory stats for /api/stats, optional Langfuse export.

Telemetry must never break a request: every exporter failure is logged and swallowed.
"""

from __future__ import annotations

import json
import statistics
import threading
from collections import Counter, deque
from datetime import UTC, datetime
from typing import Any

from athleteos.agent.graph import AgentResult
from athleteos.config import Settings
from athleteos.log import get_logger

log = get_logger("telemetry")


class Telemetry:
    def __init__(self, settings: Settings, window: int = 1000):
        self.s = settings
        self._lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=window)
        self._langfuse = None
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self._langfuse = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                log.info("langfuse export enabled", extra={"data": {"host": settings.langfuse_host}})
            except Exception as e:  # noqa: BLE001 - optional dependency/config
                log.warning("langfuse disabled", extra={"data": {"error": str(e)}})

    def record(self, result: AgentResult, request_id: str) -> None:
        entry = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "request_id": request_id,
            "route": result.route,
            "blocked": result.blocked,
            "grounded": result.grounded,
            "latency_s": result.latency_s,
            "tokens": result.tokens,
            "cost_usd": result.cost_usd,
            "citations": len(result.citations),
            "steps": [{k: v for k, v in s.items() if k in {"step", "ms"}} for s in result.steps],
        }
        with self._lock:
            self._recent.append(entry)
            try:
                self.s.traces_path.parent.mkdir(parents=True, exist_ok=True)
                with self.s.traces_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
            except OSError as e:
                log.warning("trace write failed", extra={"data": {"error": str(e)}})
        self._export_langfuse(result, request_id)

    def _export_langfuse(self, r: AgentResult, request_id: str) -> None:
        if self._langfuse is None:
            return
        try:
            root = self._langfuse.start_observation(
                name="ask", as_type="agent", input={"question": r.question},
                output={"answer": r.answer, "citations": [c["id"] for c in r.citations]},
                metadata={"request_id": request_id, "route": r.route, "latency_s": r.latency_s,
                          "grounded": r.grounded, "blocked": r.blocked},
            )
            for step in r.steps:
                kind = {"search": "retriever", "sql": "tool", "guard": "guardrail"}.get(step["step"], "span")
                root.start_observation(name=step["step"], as_type=kind, metadata=step).end()
            for call in r.llm_calls:
                root.start_observation(
                    name=f"llm:{call['step']}", as_type="generation", model=call["model"],
                    usage_details={"input": call["prompt_tokens"], "output": call["completion_tokens"]},
                    cost_details={"total": call["cost_usd"]}, metadata={"latency_s": call["latency_s"]},
                ).end()
            root.end()
        except Exception as e:  # noqa: BLE001
            log.warning("langfuse export failed", extra={"data": {"error": str(e)}})

    def stats(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._recent)
        if not items:
            return {"requests": 0}
        lat = sorted(i["latency_s"] for i in items)
        p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
        return {
            "requests": len(items),
            "latency_p50_s": round(statistics.median(lat), 3),
            "latency_p95_s": round(p95, 3),
            "avg_cost_usd": round(sum(i["cost_usd"] for i in items) / len(items), 6),
            "total_cost_usd": round(sum(i["cost_usd"] for i in items), 6),
            "avg_tokens": round(sum(i["tokens"] for i in items) / len(items), 1),
            "routes": dict(Counter(i["route"] for i in items)),
            "blocked": sum(i["blocked"] for i in items),
            "grounded_rate": round(sum(i["grounded"] for i in items) / len(items), 3),
        }

    def flush(self) -> None:
        if self._langfuse is not None:
            try:
                self._langfuse.flush()
            except Exception:  # noqa: BLE001
                pass
