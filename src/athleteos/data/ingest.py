"""Load the source spreadsheets into normalized SQLite tables and searchable athlete records.

Design rules (from the audit of the old prototype):
- one athlete = one record = one search chunk (never split a row)
- every record has a stable id used as the citation key everywhere
- structured fields go to SQL so lists/counts/filters are exact
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl

from athleteos.log import get_logger

log = get_logger("ingest")

SCHEMA_VERSION = "1"

CRICKETER_COLUMNS = {
    "Name": "name",
    "Country": "country",
    "Role": "role",
    "Batting/Bowling Style": "style",
    "Era": "era",
    "Notable Achievements": "achievements",
    "Background": "background",
}
OLYMPIAN_COLUMNS = {
    "Name": "name",
    "Sport": "sport",
    "Event": "event",
    "Olympic Medal(s)": "medals",
    "Games (Year)": "games",
    "Home State": "home_state",
    "Born": "born",
    "Background": "background",
}

DDL = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE cricketers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    country TEXT,
    role TEXT,            -- Batsman | Bowler | All-rounder | Wicket-keeper Batsman
    style TEXT,
    era TEXT,             -- original text, e.g. '2011-present'
    era_start INTEGER,
    era_end INTEGER,      -- NULL when still active
    active INTEGER NOT NULL,
    achievements TEXT,
    background TEXT
);
CREATE TABLE olympians (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sport TEXT,
    event TEXT,
    medals TEXT,          -- original text, e.g. 'Gold; Silver' or 'No medal (4th)'
    gold INTEGER NOT NULL,
    silver INTEGER NOT NULL,
    bronze INTEGER NOT NULL,
    total_medals INTEGER NOT NULL,
    games TEXT,           -- original text, e.g. 'Tokyo 2020; Paris 2024'
    home_state TEXT,
    born_year INTEGER,
    background TEXT
);
CREATE TABLE olympic_medals (
    olympian_id TEXT NOT NULL REFERENCES olympians(id),
    games TEXT NOT NULL,  -- e.g. 'Tokyo 2020'
    year INTEGER,
    medal TEXT NOT NULL   -- Gold | Silver | Bronze
);
CREATE INDEX idx_cricketers_country ON cricketers(country);
CREATE INDEX idx_olympians_sport ON olympians(sport);
CREATE INDEX idx_medals_year ON olympic_medals(year);
"""


@dataclass(frozen=True)
class AthleteRecord:
    id: str
    kind: str  # "cricketer" | "olympian"
    name: str
    text: str  # what gets embedded and shown as evidence
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class Dataset:
    cricketers: list[dict[str, Any]]
    olympians: list[dict[str, Any]]
    medals: list[dict[str, Any]]
    fingerprint: str

    @property
    def records(self) -> list[AthleteRecord]:
        return [cricketer_record(r) for r in self.cricketers] + [olympian_record(r) for r in self.olympians]


# ---------------------------------------------------------------- parsing helpers

def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def parse_era(era: str | None) -> tuple[int | None, int | None, bool]:
    """'1928-1948' -> (1928, 1948, False); '2011-present' -> (2011, None, True)."""
    if not era:
        return None, None, False
    years = [int(y) for y in re.findall(r"\d{4}", str(era))]
    active = "present" in str(era).lower()
    start = years[0] if years else None
    end = None if active else (years[1] if len(years) > 1 else start)
    return start, end, active


def parse_medals(medals: str | None, games: str | None) -> list[tuple[str, str, int | None]]:
    """Align 'Gold; Silver' with 'Tokyo 2020; Paris 2024' -> [(Gold, Tokyo 2020, 2020), ...]."""
    medal_list = [m.strip().title() for m in (medals or "").split(";")]
    medal_list = [m for m in medal_list if m in {"Gold", "Silver", "Bronze"}]
    games_list = [g.strip() for g in (games or "").split(";") if g.strip()]
    out: list[tuple[str, str, int | None]] = []
    for i, medal in enumerate(medal_list):
        game = games_list[i] if i < len(games_list) else (games_list[-1] if games_list else "")
        year = re.search(r"\d{4}", game)
        out.append((medal, game, int(year.group()) if year else None))
    return out


def _read_sheet(path: Path) -> tuple[list[str], list[tuple]]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        ws = wb.worksheets[0]
        rows = [r for r in ws.iter_rows(values_only=True) if any(c not in (None, "") for c in r)]
    finally:
        wb.close()
    if not rows:
        return [], []
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    return header, rows[1:]


def _rows_as_dicts(header: list[str], rows: list[tuple], mapping: dict[str, str]) -> list[dict[str, Any]]:
    missing = [c for c in mapping if c not in header]
    if missing:
        raise ValueError(f"missing columns {missing}")
    idx = {mapping[c]: header.index(c) for c in mapping}
    return [{k: _clean(row[i]) if i < len(row) else None for k, i in idx.items()} for row in rows]


def _unique_id(prefix: str, name: str, seen: set[str]) -> str:
    base = f"{prefix}:{slugify(name)}"
    candidate, n = base, 2
    while candidate in seen:
        candidate, n = f"{base}-{n}", n + 1
    seen.add(candidate)
    return candidate


# ---------------------------------------------------------------- loading

def load_dataset(raw_dir: Path) -> Dataset:
    """Detect each spreadsheet by its header (not its filename) and normalize it."""
    files = sorted(p for p in raw_dir.glob("*.xlsx") if not p.name.startswith("~$"))
    if not files:
        raise FileNotFoundError(f"no .xlsx files in {raw_dir}")

    digest = hashlib.sha256(SCHEMA_VERSION.encode())
    cricketers: list[dict[str, Any]] = []
    olympians: list[dict[str, Any]] = []
    medals: list[dict[str, Any]] = []
    seen: set[str] = set()

    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
        header, rows = _read_sheet(path)
        if set(CRICKETER_COLUMNS) <= set(header):
            for row in _rows_as_dicts(header, rows, CRICKETER_COLUMNS):
                if not row["name"]:
                    continue
                start, end, active = parse_era(row["era"])
                row.update(
                    id=_unique_id("cricketer", row["name"], seen),
                    era_start=start, era_end=end, active=int(active),
                )
                cricketers.append(row)
        elif set(OLYMPIAN_COLUMNS) <= set(header):
            for row in _rows_as_dicts(header, rows, OLYMPIAN_COLUMNS):
                if not row["name"]:
                    continue
                parsed = parse_medals(row["medals"], row["games"])
                born = re.search(r"\d{4}", str(row.pop("born") or ""))
                row.update(
                    id=_unique_id("olympian", row["name"], seen),
                    born_year=int(born.group()) if born else None,
                    gold=sum(m == "Gold" for m, _, _ in parsed),
                    silver=sum(m == "Silver" for m, _, _ in parsed),
                    bronze=sum(m == "Bronze" for m, _, _ in parsed),
                    total_medals=len(parsed),
                )
                olympians.append(row)
                medals += [
                    {"olympian_id": row["id"], "games": g, "year": y, "medal": m} for m, g, y in parsed
                ]
        else:
            log.warning("skipping spreadsheet with unknown columns", extra={"data": {"file": path.name}})

    log.info(
        "dataset loaded",
        extra={"data": {"cricketers": len(cricketers), "olympians": len(olympians), "medals": len(medals)}},
    )
    return Dataset(cricketers, olympians, medals, digest.hexdigest()[:16])


def build_database(ds: Dataset, db_path: Path) -> None:
    """Write a fresh SQLite file atomically (build in a temp file, then replace)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(DDL)
        con.execute("INSERT INTO meta VALUES ('fingerprint', ?)", (ds.fingerprint,))
        _insert(con, "cricketers", ds.cricketers)
        _insert(con, "olympians", ds.olympians)
        _insert(con, "olympic_medals", ds.medals)
        con.commit()
    finally:
        con.close()
    tmp.replace(db_path)
    log.info("database built", extra={"data": {"path": str(db_path), "fingerprint": ds.fingerprint}})


def _insert(con: sqlite3.Connection, table: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = [c[1] for c in con.execute(f"PRAGMA table_info({table})")]
    con.executemany(
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
        [tuple(r.get(c) for c in cols) for r in rows],
    )


def database_fingerprint(db_path: Path) -> str | None:
    if not db_path.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        finally:
            con.close()
        return row[0] if row else None
    except sqlite3.Error:
        return None


# ---------------------------------------------------------------- search records

def _line(label: str, value: Any) -> str:
    return f"{label}: {value}." if value not in (None, "") else ""


def cricketer_record(r: dict[str, Any]) -> AthleteRecord:
    text = " ".join(filter(None, [
        f"Cricketer profile: {r['name']} ({r.get('country') or 'unknown country'}).",
        _line("Role", r.get("role")),
        _line("Batting/bowling style", r.get("style")),
        _line("Era", r.get("era")),
        _line("Notable achievements", r.get("achievements")),
        _line("Background", r.get("background")),
    ]))
    return AthleteRecord(r["id"], "cricketer", r["name"], text, r)


def olympian_record(r: dict[str, Any]) -> AthleteRecord:
    text = " ".join(filter(None, [
        f"Indian Olympian profile: {r['name']}.",
        _line("Sport", r.get("sport")),
        _line("Event", r.get("event")),
        _line("Olympic medals", r.get("medals")),
        _line("Games", r.get("games")),
        _line("Home state", r.get("home_state")),
        _line("Born", r.get("born_year")),
        _line("Background", r.get("background")),
    ]))
    return AthleteRecord(r["id"], "olympian", r["name"], text, r)
