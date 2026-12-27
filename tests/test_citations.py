from athleteos.agent.graph import verify_citations


def test_drops_unknown_ids_inline_and_in_list():
    text, cites = verify_citations(
        "Bradman averaged 99.94 [cricketer:don-bradman]. Kohli is great [cricketer:virat-kohli].",
        ["cricketer:don-bradman", "cricketer:virat-kohli", "made:up"],
        {"cricketer:don-bradman"},
    )
    assert "[cricketer:virat-kohli]" not in text
    assert "[cricketer:don-bradman]" in text
    assert cites == ["cricketer:don-bradman"]


def test_multi_id_brackets_and_plain_brackets():
    text, cites = verify_citations(
        "Two of them [olympian:a, olympian:b]. Note [this is not a citation].",
        [], {"olympian:a"},
    )
    assert "[olympian:a]" in text and "olympian:b" not in text
    assert "[this is not a citation]" in text
    assert cites == ["olympian:a"]
