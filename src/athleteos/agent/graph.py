"""The AthleteOS agent as a LangGraph state machine.

    START ─┬─► guard ─┐
           └─► route ─┴─► dispatch ─┬─► sql ────┐
                                    ├─► search ─┼─► answer ─► END
                                    └─► (refuse) ──────────► END

guard and route run in parallel (saves one round-trip of latency). For "both", sql and search
run in parallel too. The answer step only sees evidence the tools returned, and citation ids are
verified in code — the model cannot cite something it was not shown.
"""

from __future__ import annotations

import operator
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from athleteos.agent import prompts
from athleteos.config import Settings
from athleteos.guardrails import clean_question
from athleteos.llm import LLM, JSONGenerationError, LLMError, Usage
from athleteos.log import get_logger
from athleteos.retrieval.index import Hit, HybridIndex
from athleteos.tools.sql_tool import SQLResult, SQLTool

log = get_logger("agent")

ROUTES = {"sql", "search", "both", "none"}
_ID = re.compile(r"^(?:cricketer|olympian):[a-z0-9-]+$|^sql$")
_BRACKET = re.compile(r"\[([^\[\]]+)\]")


class State(TypedDict, total=False):
    question: str
    usage: Usage
    blocked: bool
    block_reason: str
    route: str
    router_injection: bool
    search_query: str
    kind: str | None
    sql: SQLResult | None
    hits: list[Hit]
    answer: str
    citations: list[str]
    grounded: bool
    steps: Annotated[list[dict[str, Any]], operator.add]


@dataclass
class AgentResult:
    question: str
    answer: str
    route: str
    citations: list[dict[str, str]]
    grounded: bool
    blocked: bool = False
    sql: str | None = None
    sql_rows: int = 0
    hits: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    latency_s: float = 0.0
    throttle_s: float = 0.0
    tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _step(name: str, start: float, **info: Any) -> dict[str, Any]:
    return {"step": name, "ms": round((time.perf_counter() - start) * 1000), **info}


def format_sql_evidence(r: SQLResult, max_cell: int = 300) -> str:
    if r.error:
        return f"SQL query failed: {r.error}"
    if not r.rows:
        return f"SQL query:\n{r.sql}\nreturned 0 rows."
    lines = [" | ".join(r.columns)]
    for row in r.rows:
        lines.append(" | ".join("" if v is None else str(v)[:max_cell] for v in row))
    note = f" (truncated to first {len(r.rows)})" if r.truncated else ""
    return f"SQL query:\n{r.sql}\nreturned {len(r.rows)} rows{note}:\n" + "\n".join(lines)


def format_hits(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.id}] {h.text}" for h in hits)


def verify_citations(answer: str, cited: list[str], allowed: set[str]) -> tuple[str, list[str]]:
    """Drop any citation id the model was not shown, both from the list and inline."""

    def fix(m: re.Match[str]) -> str:
        parts = [p.strip() for p in m.group(1).split(",")]
        if not all(_ID.match(p) for p in parts):
            return m.group(0)  # ordinary bracketed text, not a citation
        kept = [p for p in parts if p in allowed]
        return f"[{', '.join(kept)}]" if kept else ""

    clean = _BRACKET.sub(fix, answer)
    inline = [p.strip() for m in _BRACKET.finditer(clean) for p in m.group(1).split(",") if p.strip() in allowed]
    ordered = list(dict.fromkeys([c for c in cited if c in allowed] + inline))
    return re.sub(r"[ \t]+([.,;:])", r"\1", clean).strip(), ordered


class Agent:
    def __init__(self, settings: Settings, llm: LLM, index: HybridIndex, sql_tool: SQLTool,
                 catalog: dict[str, tuple[str, str]], facts: str = ""):
        self.s = settings
        self.llm = llm
        self.index = index
        self.sql_tool = sql_tool
        self.catalog = catalog  # record id -> (name, kind)
        self.router_prompt = prompts.ROUTER.replace("{facts}", facts or "(not provided)")
        self.graph = self._build()

    # ------------------------------------------------------------------ nodes

    def guard(self, state: State) -> State:
        t = time.perf_counter()
        if not self.s.guard_enabled or not self.llm.has_guard_model:
            # No dedicated classifier (e.g. Gemini): the router's prompt_injection flag is the check.
            return {"blocked": False, "steps": [_step("guard", t, skipped="router flag only")]}
        try:
            score = self.llm.injection_score(state["question"], state["usage"])
        except LLMError:
            score = 0.0  # fail open on the classifier only; SQL and prompt rules still apply
        blocked = score >= self.s.guard_threshold
        return {"blocked": blocked, "block_reason": "prompt_injection" if blocked else "",
                "steps": [_step("guard", t, injection_score=round(score, 4), blocked=blocked)]}

    def route(self, state: State) -> State:
        t = time.perf_counter()
        try:
            data = self.llm.json("route", self.router_prompt, state["question"], usage=state["usage"], max_tokens=400)
        except JSONGenerationError:  # the model refused to classify (typical for jailbreak attempts)
            data = {"route": "none", "reason": "router could not classify the request"}
        route = str(data.get("route", "")).lower()
        if route not in ROUTES:
            route = "both"  # safest fallback: gather all evidence
        kind = data.get("kind") if data.get("kind") in {"cricketer", "olympian"} else None
        query = str(data.get("search_query") or state["question"])
        injection = data.get("prompt_injection") is True and self.s.guard_enabled
        return {"route": route, "kind": kind, "search_query": query, "router_injection": injection,
                "steps": [_step("route", t, route=route, kind=kind, injection=injection,
                                reason=data.get("reason", ""))]}

    def dispatch(self, state: State) -> State:
        if state.get("router_injection") and not state.get("blocked"):
            return {"blocked": True, "block_reason": "prompt_injection (router)"}
        return {}

    def next_after_dispatch(self, state: State) -> list[str] | str:
        if state.get("blocked") or state.get("route") == "none":
            return "refuse"
        return {"sql": ["sql"], "search": ["search"], "both": ["sql", "search"]}[state["route"]]

    def run_sql(self, state: State) -> State:
        t = time.perf_counter()
        r = self.sql_tool.run(state["question"], state["usage"])
        return {"sql": r, "steps": [_step("sql", t, sql=r.sql, rows=len(r.rows), error=r.error or None)]}

    def run_search(self, state: State) -> State:
        t = time.perf_counter()
        hits = self.index.search(state.get("search_query") or state["question"], kind=state.get("kind"))
        if not hits and state.get("kind"):
            hits = self.index.search(state.get("search_query") or state["question"])
        return {"hits": hits, "steps": [_step("search", t, hits=[(h.id, round(h.score, 2)) for h in hits])]}

    def refuse(self, state: State) -> State:
        msg = prompts.BLOCKED if state.get("blocked") else prompts.OUT_OF_SCOPE
        return {"answer": msg, "citations": [], "grounded": False}

    def answer(self, state: State) -> State:
        t = time.perf_counter()
        sql: SQLResult | None = state.get("sql")
        hits: list[Hit] = state.get("hits") or []
        allowed: set[str] = {h.id for h in hits}
        parts: list[str] = []
        if sql is not None:
            parts.append(format_sql_evidence(sql))
            if sql.rows:
                allowed |= {"sql", *sql.record_ids}
        if hits:
            parts.append("Profiles:\n" + format_hits(hits))
        if not allowed:
            return {"answer": prompts.NO_DATA, "citations": [], "grounded": False,
                    "steps": [_step("answer", t, skipped="no evidence")]}

        user = f"Question: {state['question']}\n\nEVIDENCE\n" + "\n\n".join(parts)
        data = self.llm.json("answer", prompts.ANSWER, user, model=self.s.answer_model,
                             usage=state["usage"], max_tokens=2500)
        raw = str(data.get("answer", "")).replace("\u3010", "[").replace("\u3011", "]")  # 【id】 -> [id]
        text, cites = verify_citations(raw, [str(c) for c in data.get("citations") or []], allowed)
        grounded = bool(data.get("grounded", True)) and bool(cites)
        return {"answer": text or prompts.NO_DATA, "citations": cites, "grounded": grounded,
                "steps": [_step("answer", t, citations=len(cites))]}

    # ------------------------------------------------------------------ graph

    def _build(self):
        g = StateGraph(State)
        g.add_node("guard", self.guard)
        g.add_node("route", self.route)
        g.add_node("dispatch", self.dispatch)
        g.add_node("sql", self.run_sql)
        g.add_node("search", self.run_search)
        g.add_node("refuse", self.refuse)
        g.add_node("answer", self.answer)
        g.add_edge(START, "guard")
        g.add_edge(START, "route")
        g.add_edge(["guard", "route"], "dispatch")
        g.add_conditional_edges("dispatch", self.next_after_dispatch, ["sql", "search", "refuse"])
        g.add_edge("sql", "answer")
        g.add_edge("search", "answer")
        g.add_edge("answer", END)
        g.add_edge("refuse", END)
        return g.compile()

    # ------------------------------------------------------------------ public

    def ask(self, question: str) -> AgentResult:
        start = time.perf_counter()
        check = clean_question(question, self.s.max_question_chars)
        if not check.ok:
            return AgentResult(question, check.reason, "none", [], False, blocked=True)
        usage = Usage()
        try:
            state: State = self.graph.invoke({"question": check.text, "usage": usage, "steps": []})
        except LLMError as e:
            log.error("agent failed", extra={"data": {"error": str(e)}})
            return AgentResult(check.text, str(e), "error", [], False,
                               latency_s=round(time.perf_counter() - start, 3),
                               tokens=usage.total_tokens, cost_usd=usage.cost_usd, llm_calls=usage.calls)
        sql: SQLResult | None = state.get("sql")
        result = AgentResult(
            question=check.text,
            answer=state.get("answer", prompts.NO_DATA),
            route="blocked" if state.get("blocked") else state.get("route", "none"),
            citations=[self._describe(c) for c in state.get("citations", [])],
            grounded=state.get("grounded", False),
            blocked=bool(state.get("blocked")),
            sql=sql.sql if sql else None,
            sql_rows=len(sql.rows) if sql else 0,
            hits=[{"id": h.id, "name": h.name, "score": round(h.score, 3)} for h in state.get("hits") or []],
            steps=state.get("steps", []),
            latency_s=round(time.perf_counter() - start, 3),
            throttle_s=round(usage.throttle_s, 3),
            tokens=usage.total_tokens,
            cost_usd=usage.cost_usd,
            llm_calls=usage.calls,
        )
        log.info("answered", extra={"data": {
            "route": result.route, "latency_s": result.latency_s, "tokens": result.tokens,
            "cost_usd": result.cost_usd, "citations": len(result.citations),
        }})
        return result

    def _describe(self, cid: str) -> dict[str, str]:
        if cid == "sql":
            return {"id": "sql", "name": "Database query", "kind": "sql"}
        name, kind = self.catalog.get(cid, (cid, "unknown"))
        return {"id": cid, "name": name, "kind": kind}
