"""Text-to-SQL tool: schema-aware generation → AST validation → read-only execution → one repair."""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from athleteos.guardrails import GuardrailError, validate_sql
from athleteos.llm import LLM, Usage
from athleteos.log import get_logger

log = get_logger("sql_tool")

SQL_TIME_BUDGET_S = 2.0


@dataclass
class SQLResult:
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    error: str = ""
    record_ids: list[str] = field(default_factory=list)


def open_readonly(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    con.execute("PRAGMA query_only = ON")
    return con


def describe_schema(db_path: Path) -> str:
    """Schema + distinct values of categorical columns, so the model filters on real values."""
    con = open_readonly(db_path)
    try:
        def distinct(table: str, col: str) -> str:
            vals = [r[0] for r in con.execute(f"SELECT DISTINCT {col} FROM {table} WHERE {col} IS NOT NULL ORDER BY 1")]
            return ", ".join(map(str, vals))

        return f"""SQLite tables (all text values are case-sensitive; use exactly the values listed):

cricketers(id TEXT, name TEXT, country TEXT, role TEXT, style TEXT, era TEXT, era_start INT,
           era_end INT /* NULL if still active */, active INT /* 1 = still playing */,
           achievements TEXT, background TEXT)
  country values: {distinct('cricketers', 'country')}
  role values: {distinct('cricketers', 'role')}

olympians(id TEXT, name TEXT, sport TEXT, event TEXT, medals TEXT, gold INT, silver INT, bronze INT,
          total_medals INT, games TEXT, home_state TEXT, born_year INT, background TEXT)
  -- all olympians are Indian; medals text 'No medal (4th)' means total_medals = 0
  sport values: {distinct('olympians', 'sport')}
  home_state values: {distinct('olympians', 'home_state')}

olympic_medals(olympian_id TEXT REFERENCES olympians(id), games TEXT, year INT, medal TEXT)
  -- one row per medal won; medal values: Gold, Silver, Bronze
  games values: {distinct('olympic_medals', 'games')}
"""
    finally:
        con.close()


SYSTEM = """You write one SQLite SELECT query that answers the user's question about athletes.

{schema}

Rules:
- Output JSON: {{"sql": "<query>"}}. Nothing else.
- Read-only SELECT only. Use only the tables above.
- When the answer is about specific athletes, SELECT the `id` and `name` columns plus the fields needed.
- For free-text facts (records, nicknames, achievements) use LIKE on achievements/background with '%...%'.
- Use LIKE with wildcards for partial names (e.g. name LIKE '%Tendulkar%').
- Use single quotes for string literals. Order results sensibly.
- When joining olympic_medals to list athletes, use SELECT DISTINCT so each athlete appears once.
- For superlatives ("most", "oldest", "top"), return the top 10 ordered rows (with the ranking value) so
  ties are visible; otherwise do not add a LIMIT.
"""


class SQLTool:
    def __init__(self, llm: LLM, db_path: Path, row_limit: int):
        self.llm = llm
        self.db_path = db_path
        self.row_limit = row_limit
        self._schema = describe_schema(db_path)
        self._con = open_readonly(db_path)
        self._lock = threading.Lock()  # one shared read-only connection, serialized

    def execute(self, sql: str) -> SQLResult:
        safe = validate_sql(sql, self.row_limit + 1)  # fetch one extra row to detect truncation
        deadline = time.monotonic() + SQL_TIME_BUDGET_S
        with self._lock:
            self._con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
            try:
                cur = self._con.execute(safe)
                rows = [list(r) for r in cur.fetchall()]
                columns = [d[0] for d in cur.description or []]
            finally:
                self._con.set_progress_handler(None, 0)
        truncated = len(rows) > self.row_limit
        rows = rows[: self.row_limit]
        ids = []
        if "id" in columns:
            i = columns.index("id")
            ids = [r[i] for r in rows if isinstance(r[i], str)]
        return SQLResult(validate_sql(sql, self.row_limit), columns, rows, truncated, record_ids=ids)

    def run(self, question: str, usage: Usage | None = None) -> SQLResult:
        system = SYSTEM.format(schema=self._schema)
        user = f"Question: {question}"
        last_error = ""
        sql = ""
        for attempt in range(2):
            data = self.llm.json("sql", system, user, usage=usage, max_tokens=1200)
            sql = str(data.get("sql", ""))
            try:
                result = self.execute(sql)
                log.info("sql ok", extra={"data": {"sql": result.sql, "rows": len(result.rows), "attempt": attempt}})
                return result
            except (GuardrailError, sqlite3.Error) as e:
                last_error = str(e)
                log.warning("sql rejected", extra={"data": {"sql": sql, "error": last_error}})
                user = (
                    f"Question: {question}\n\nYour previous query:\n{sql}\nfailed with: {last_error}\n"
                    "Write a corrected query."
                )
        return SQLResult(sql, [], [], False, error=last_error)

    def close(self) -> None:
        self._con.close()
