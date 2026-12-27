"""MCP server: exposes AthleteOS tools to Claude Desktop, Cursor or any MCP client.

    athleteos mcp            # stdio transport (what desktop clients launch)
"""

from __future__ import annotations

import sqlite3
from typing import Any

from mcp.server.mcpserver import MCPServer

from athleteos.guardrails import GuardrailError
from athleteos.runtime import get_runtime

server = MCPServer(
    name="athleteos",
    instructions=(
        "AthleteOS answers questions about international cricketers and Indian Olympians. "
        "Use `ask` for natural-language questions (it routes to SQL or search and cites sources). "
        "Use `run_sql` for exact read-only queries, `search_athletes` for fuzzy lookups and "
        "`get_athlete` to fetch a full record by id."
    ),
)


@server.tool(description="Answer a question about the athletes, with verified citations.")
def ask(question: str) -> dict[str, Any]:
    r = get_runtime().agent.ask(question)
    return {"answer": r.answer, "route": r.route, "citations": r.citations, "sql": r.sql}


@server.tool(description="Hybrid semantic + keyword search over athlete profiles. kind: 'cricketer' or 'olympian'.")
def search_athletes(query: str, kind: str | None = None, top_k: int = 5) -> list[dict[str, Any]]:
    hits = get_runtime().index.search(query, top_k=max(1, min(top_k, 20)), kind=kind)
    return [{"id": h.id, "name": h.name, "kind": h.kind, "score": round(h.score, 3), "text": h.text} for h in hits]


@server.tool(description=(
    "Run one read-only SQLite SELECT. Tables: cricketers, olympians, olympic_medals. "
    "Writes, PRAGMA and unknown tables are rejected; results are capped."
))
def run_sql(sql: str) -> dict[str, Any]:
    try:
        r = get_runtime().sql_tool.execute(sql)
    except (GuardrailError, sqlite3.Error) as e:
        return {"error": str(e)}
    return {"sql": r.sql, "columns": r.columns, "rows": r.rows, "truncated": r.truncated}


@server.tool(description="Fetch the full record for an athlete id (e.g. 'olympian:neeraj-chopra') or exact name.")
def get_athlete(id_or_name: str) -> dict[str, Any]:
    rt = get_runtime()
    key = id_or_name.strip()
    athlete_id = key if key in rt.agent.catalog else next(
        (i for i, (name, _) in rt.agent.catalog.items() if name.lower() == key.lower()), None
    )
    if athlete_id is None:
        return {"error": f"no athlete found for {id_or_name!r}"}
    table = "cricketers" if athlete_id.startswith("cricketer:") else "olympians"
    # athlete_id comes from our own catalog (pattern kind:slug), so it is safe to inline
    r = rt.sql_tool.execute(f"SELECT * FROM {table} WHERE id = '{athlete_id}'")
    return dict(zip(r.columns, r.rows[0], strict=True)) if r.rows else {"error": "not found"}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
