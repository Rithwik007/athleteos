"""Builds the process-wide runtime once: data → SQLite → index → agent.

The index is (re)built automatically when the source data or embedding models change,
so a fresh deploy never starts with an empty knowledge base.
"""

from __future__ import annotations

import atexit
import os
import sqlite3
import threading
from dataclasses import dataclass

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from athleteos.agent.graph import Agent  # noqa: E402
from athleteos.config import Settings, get_settings  # noqa: E402
from athleteos.data.ingest import build_database, database_fingerprint, load_dataset  # noqa: E402
from athleteos.llm import LLM  # noqa: E402
from athleteos.log import get_logger  # noqa: E402
from athleteos.retrieval.index import HybridIndex  # noqa: E402
from athleteos.tools.sql_tool import SQLTool  # noqa: E402

log = get_logger("runtime")


@dataclass
class Runtime:
    settings: Settings
    index: HybridIndex
    sql_tool: SQLTool
    agent: Agent
    fingerprint: str
    counts: dict[str, int]


def prepare_data(settings: Settings, index: HybridIndex, force: bool = False) -> str:
    ds = load_dataset(settings.raw_data_dir)
    if force or database_fingerprint(settings.db_path) != ds.fingerprint:
        build_database(ds, settings.db_path)
    if force or not index.is_current(ds.fingerprint):
        index.rebuild(ds.records, ds.fingerprint)
    else:
        log.info("index is current", extra={"data": {"fingerprint": ds.fingerprint}})
    return ds.fingerprint


def load_catalog(settings: Settings) -> dict[str, tuple[str, str]]:
    con = sqlite3.connect(f"file:{settings.db_path.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT id, name, 'cricketer' FROM cricketers UNION ALL SELECT id, name, 'olympian' FROM olympians"
        ).fetchall()
    finally:
        con.close()
    return {r[0]: (r[1], r[2]) for r in rows}


def describe_facts(settings: Settings) -> str:
    con = sqlite3.connect(f"file:{settings.db_path.as_posix()}?mode=ro", uri=True)
    try:
        def vals(sql: str) -> str:
            return ", ".join(str(r[0]) for r in con.execute(sql))

        n_c = con.execute("SELECT COUNT(*) FROM cricketers").fetchone()[0]
        n_o = con.execute("SELECT COUNT(*) FROM olympians").fetchone()[0]
        return (
            f"- {n_c} cricketers. Countries: {vals('SELECT DISTINCT country FROM cricketers ORDER BY 1')}. "
            f"Roles: {vals('SELECT DISTINCT role FROM cricketers ORDER BY 1')}.\n"
            f"- {n_o} Indian Olympians. Sports: {vals('SELECT DISTINCT sport FROM olympians ORDER BY 1')}. "
            f"Games: {vals('SELECT DISTINCT games FROM olympic_medals ORDER BY year')}."
        )
    finally:
        con.close()


_runtime: Runtime | None = None
_lock = threading.Lock()


def get_runtime(settings: Settings | None = None) -> Runtime:
    global _runtime
    with _lock:
        if _runtime is None:
            s = settings or get_settings()
            s.var_dir.mkdir(parents=True, exist_ok=True)
            index = HybridIndex(s)
            atexit.register(index.close)  # close Qdrant cleanly before interpreter teardown
            fp = prepare_data(s, index)
            sql_tool = SQLTool(LLM(s), s.db_path, s.sql_row_limit)
            catalog = load_catalog(s)
            counts = {
                "cricketers": sum(1 for _, k in catalog.values() if k == "cricketer"),
                "olympians": sum(1 for _, k in catalog.values() if k == "olympian"),
                "indexed": index.count(),
            }
            index.search("warm up the models")  # first ONNX call is slow; pay it at startup
            agent = Agent(s, sql_tool.llm, index, sql_tool, catalog, describe_facts(s))
            _runtime = Runtime(s, index, sql_tool, agent, fp, counts)
        return _runtime
