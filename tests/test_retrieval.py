"""Real hybrid index (ONNX models). Marked slow: first run downloads ~150 MB of models."""

import pytest

from athleteos.retrieval.index import HybridIndex

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def index(tmp_path_factory, raw_dir):
    from athleteos.config import PROJECT_ROOT, Settings
    from athleteos.data.ingest import load_dataset

    s = Settings(groq_api_key="x", var_dir=tmp_path_factory.mktemp("var"), raw_data_dir=raw_dir,
                 model_cache_dir=PROJECT_ROOT / "var" / "models")
    idx = HybridIndex(s)
    ds = load_dataset(raw_dir)
    idx.rebuild(ds.records, ds.fingerprint)
    yield idx
    idx.close()


@pytest.mark.parametrize("query, expected", [
    ("Who is Neeraj Chopra?", "olympian:neeraj-chopra"),
    ("greatest batsman with a test average near 100", "cricketer:don-bradman"),
    ("Sachin", "cricketer:sachin-tendulkar"),
    ("boxer from Manipur", "olympian:mary-kom"),
])
def test_top_hit(index, query, expected):
    assert index.search(query)[0].id == expected


def test_off_topic_returns_nothing(index):
    assert index.search("best pizza recipe") == []


def test_rebuild_is_idempotent(index):
    n = index.count()
    from athleteos.data.ingest import load_dataset
    ds = load_dataset(index.s.raw_data_dir)
    index.rebuild(ds.records, ds.fingerprint)
    assert index.count() == n == 151
    assert index.is_current(ds.fingerprint)
