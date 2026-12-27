"""Guardrails: user-input checks and SQL safety.

Defence in depth for the text-to-SQL tool:
1. sqlglot AST check — exactly one read-only SELECT over allow-listed tables
2. LIMIT enforced/capped in the AST (not by string concatenation)
3. execution on a read-only SQLite connection with query_only and a time budget
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

ALLOWED_TABLES = frozenset({"cricketers", "olympians", "olympic_medals"})

_FORBIDDEN = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
    exp.Command, exp.Pragma, exp.Attach, exp.Detach, exp.Transaction,
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class GuardrailError(ValueError):
    """Raised when input or generated SQL is rejected. Message is safe to show users."""


@dataclass(frozen=True)
class InputCheck:
    ok: bool
    text: str
    reason: str = ""


def clean_question(text: str, max_chars: int) -> InputCheck:
    text = _CONTROL.sub("", text or "").strip()
    if not text:
        return InputCheck(False, text, "Please type a question.")
    if len(text) > max_chars:
        return InputCheck(False, text, f"Questions are limited to {max_chars} characters.")
    return InputCheck(True, text)


def validate_sql(sql: str, row_limit: int) -> str:
    """Return a safe, normalized SQLite query or raise GuardrailError."""
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        raise GuardrailError("empty SQL")
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise GuardrailError(f"SQL does not parse: {e}") from e
    if len(statements) != 1:
        raise GuardrailError("exactly one SQL statement is allowed")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise GuardrailError("only SELECT queries are allowed")
    if any(tree.find_all(*_FORBIDDEN)):
        raise GuardrailError("only read-only queries are allowed")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = {t.name.lower() for t in tree.find_all(exp.Table)}
    unknown = tables - ALLOWED_TABLES - cte_names
    if unknown:
        raise GuardrailError(f"unknown table(s): {', '.join(sorted(unknown))}")
    if not tables:
        raise GuardrailError("query must read from an athlete table")

    limit = tree.args.get("limit")
    current = None
    if isinstance(limit, exp.Limit):
        try:
            current = int(limit.expression.name)
        except (TypeError, ValueError, AttributeError):
            current = None
    if current is None or current > row_limit:
        tree = tree.limit(row_limit, copy=False)
    return tree.sql(dialect="sqlite")
