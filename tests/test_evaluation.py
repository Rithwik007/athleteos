from athleteos.evaluation import gate, score_case, summarize

IDS = {"cricketer:don-bradman"}


def test_lookup_needs_citation_and_text():
    case = {"type": "lookup", "allowed_routes": ["search"], "expect_id": "cricketer:don-bradman",
            "expect_text": ["Australia"]}
    good = {"route": "search", "answer": "Bradman of Australia", "citations": [{"id": "cricketer:don-bradman"}]}
    bad = {"route": "search", "answer": "Bradman of Australia", "citations": []}
    assert score_case(case, good, IDS).correct
    assert not score_case(case, bad, IDS).correct


def test_count_matches_whole_number_only():
    case = {"type": "count", "allowed_routes": ["sql"], "expect_number": 20}
    assert score_case(case, {"route": "sql", "answer": "There are **20** cricketers", "citations": []}, IDS).correct
    assert not score_case(case, {"route": "sql", "answer": "There are 200", "citations": []}, IDS).correct


def test_list_recall_is_accent_and_case_insensitive():
    case = {"type": "list", "allowed_routes": ["sql"], "expect_names": ["P. V. Sindhu", "Mary Kom"]}
    r = score_case(case, {"route": "sql", "answer": "- p v sindhu\n- MARY KOM", "citations": []}, IDS)
    assert r.recall == 1.0


def test_gate_flags_regressions():
    rows = [{"type": "count", "route": "sql", "route_ok": True, "correct": False, "recall": None,
             "citations_valid": True, "latency_s": 1.0, "cost_usd": 0.0, "tokens": 10}]
    failures = gate(summarize(rows))
    assert any("fact_accuracy" in f for f in failures)
