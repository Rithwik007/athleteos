import sqlite3

from athleteos.data.ingest import database_fingerprint, parse_era, parse_medals, slugify


def test_parse_era():
    assert parse_era("1928-1948") == (1928, 1948, False)
    assert parse_era("2011-present") == (2011, None, True)
    assert parse_era(None) == (None, None, False)


def test_parse_medals_aligns_games():
    assert parse_medals("Gold; Silver", "Tokyo 2020; Paris 2024") == [
        ("Gold", "Tokyo 2020", 2020), ("Silver", "Paris 2024", 2024)]
    assert parse_medals("No medal (4th)", "Tokyo 2020") == []
    # more medals than games: reuse the last games entry instead of dropping a medal
    assert parse_medals("Bronze; Bronze", "Beijing 2008") == [
        ("Bronze", "Beijing 2008", 2008), ("Bronze", "Beijing 2008", 2008)]


def test_slugify():
    assert slugify("P. V. Sindhu") == "p-v-sindhu"
    assert slugify("Inzamam-ul-Haq") == "inzamam-ul-haq"


def test_dataset_counts_and_ids(db):
    assert len(db.cricketers) == 129
    assert len(db.olympians) == 22
    ids = [r.id for r in db.records]
    assert len(ids) == len(set(ids)), "record ids must be unique"
    neeraj = next(o for o in db.olympians if o["name"] == "Neeraj Chopra")
    assert (neeraj["gold"], neeraj["silver"], neeraj["total_medals"], neeraj["born_year"]) == (1, 1, 2, 1997)


def test_one_record_per_athlete_with_context(db):
    rec = next(r for r in db.records if r.id == "cricketer:don-bradman")
    assert rec.text.startswith("Cricketer profile: Don Bradman (Australia).")
    assert "99.94" in rec.text  # the whole row is in one chunk, never split


def test_database_tables(settings, db):
    con = sqlite3.connect(settings.db_path)
    assert con.execute("SELECT COUNT(*) FROM cricketers").fetchone()[0] == 129
    assert con.execute("SELECT COUNT(*) FROM olympic_medals").fetchone()[0] == sum(
        o["total_medals"] for o in db.olympians)
    paris = {r[0] for r in con.execute("SELECT olympian_id FROM olympic_medals WHERE games='Paris 2024'")}
    assert "olympian:neeraj-chopra" in paris
    con.close()
    assert database_fingerprint(settings.db_path) == db.fingerprint
