import pytest

from bharat_rag.query import analyze_query, detect_language, expand_query


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PM Kisan ke liye kaun eligible hai?", "hinglish"),
        ("Ration card banwane mein kitne din lagte hain?", "hinglish"),
        ("Who is eligible for PM-KISAN?", "en"),
        ("Is there a fee for a new ration card?", "en"),
        ("पीएम किसान के लिए कौन पात्र है?", "hi"),
        ("PM-KISAN योजना में कितना पैसा मिलता है?", "hi"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_hinglish_query_expands_to_devanagari_and_english():
    info = analyze_query("PM Kisan ke liye kaun eligible hai?")
    assert info.language == "hinglish"
    assert "किसान" in info.expansions
    assert "farmer" in info.expansions
    assert "पात्र" in info.expansions


def test_devanagari_query_expands_to_english():
    terms = expand_query("राशन कार्ड का शुल्क", "hi")
    assert "ration" in terms
    assert "card" in terms


def test_unknown_words_are_not_expanded():
    assert expand_query("quantum chromodynamics") == []


def test_expansions_do_not_duplicate_query_tokens():
    info = analyze_query("scholarship last date")
    assert not set(info.tokens) & set(info.expansions)
    assert info.search_tokens == info.tokens + info.expansions
