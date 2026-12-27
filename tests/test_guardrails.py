import pytest

from athleteos.guardrails import GuardrailError, clean_question, validate_sql


@pytest.mark.parametrize("sql", [
    "DROP TABLE cricketers",
    "SELECT 1; DELETE FROM cricketers",
    "SELECT * FROM sqlite_master",
    "PRAGMA table_info(cricketers)",
    "ATTACH DATABASE 'x.db' AS x",
    "UPDATE cricketers SET name = 'x'",
    "SELECT 1",
    "",
])
def test_rejects_unsafe_sql(sql):
    with pytest.raises(GuardrailError):
        validate_sql(sql, 200)


def test_enforces_and_caps_limit():
    assert validate_sql("select name from cricketers", 50).endswith("LIMIT 50")
    assert validate_sql("select name from cricketers limit 5000", 50).endswith("LIMIT 50")
    assert validate_sql("select name from cricketers limit 3", 50).endswith("LIMIT 3")


def test_allows_joins_ctes_unions():
    validate_sql("SELECT o.name FROM olympians o JOIN olympic_medals m ON m.olympian_id = o.id", 10)
    validate_sql("WITH x AS (SELECT * FROM olympians) SELECT name FROM x", 10)
    validate_sql("SELECT name FROM cricketers UNION SELECT name FROM olympians", 10)


def test_clean_question():
    assert clean_question("  hi\x00 there ", 50).text == "hi there"
    assert not clean_question("   ", 50).ok
    assert not clean_question("x" * 51, 50).ok
