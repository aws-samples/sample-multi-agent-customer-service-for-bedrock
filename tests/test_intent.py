"""Edge cases of the keyword scorer in agents/intent.py (no AWS calls).

These pin the scorer's documented rules: word-boundary matching for single
words, substring matching for phrases, confidence as the winner's share of the
total score, the strict UNKNOWN threshold, and the declared tie-break order.
"""

from __future__ import annotations

import json

import pytest

from agents import intent
from agents.intent import CONFIDENCE_THRESHOLD, KEYWORD_WEIGHTS, classify, classify_intent_json, classify_intent_payload


# --------------------------------------------------------------------------- #
# No evidence
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("query", ["", "   ", "\n\t", None])
def test_empty_query_is_unknown_with_zero_confidence(query):
    payload = classify_intent_payload(query)
    assert payload["intent"] == "UNKNOWN"
    assert payload["confidence"] == 0.0
    assert payload["recommended_agent"] == "clarify"


def test_no_keyword_is_unknown():
    assert classify("Hello there, nice day")[:2] == ("UNKNOWN", 0.0)


# --------------------------------------------------------------------------- #
# Matching rules
# --------------------------------------------------------------------------- #
def test_matching_ignores_case_and_punctuation():
    assert classify("BALANCE?!")[0] == "BILLING"
    assert classify("What's my Balance.")[0] == "BILLING"


@pytest.mark.parametrize(
    "query",
    [
        "one billion pounds",  # "bill" at the start of a longer word
        "my payday",           # "pay" at the start
        "I prepay",            # "pay" at the end
        "a rebooking",         # "book" in the middle
    ],
)
def test_single_words_match_only_whole_words(query):
    assert classify(query)[:2] == ("UNKNOWN", 0.0)


def test_phrases_match_as_substrings():
    # Phrases match inside longer words too, unlike single words: in the score
    # that decides the route, and in the keywords the reasoning lists.
    assert intent._score_text("both my direct debits")["BILLING"] == 1.5
    assert classify("both my direct debits")[0] == "BILLING"
    assert intent._matched_keywords("both my direct debits")["BILLING"] == ["direct debit"]
    assert "meter reading" in intent._matched_keywords("two meter readings")["SCHEDULING"]
    assert intent._matched_keywords("I'm on economy 7")["BILLING"] == ["economy 7"]


def test_reasoning_lists_whole_words_only():
    assert intent._matched_keywords("one billion pounds") == {"BILLING": [], "SCHEDULING": [], "ESCALATION": []}


def test_a_repeated_keyword_counts_once():
    assert intent._score_text("bill bill bill") == intent._score_text("bill")


def test_weights_add_up_within_an_intent():
    # "meter reading" (1.5) + "meter" (0.9) + "reading" (0.7)
    assert intent._score_text("meter reading")["SCHEDULING"] == pytest.approx(3.1)


# --------------------------------------------------------------------------- #
# Confidence and the threshold
# --------------------------------------------------------------------------- #
def test_confidence_is_the_winners_share_of_the_total():
    # "bill" 1.0 (BILLING) vs "complaint" 1.4 (ESCALATION): 1.4 / 2.4
    label, confidence, _ = classify("bill complaint")
    assert label == "ESCALATION"
    assert confidence == round(1.4 / 2.4, 4)


def test_threshold_is_strict():
    # "charge" 1.0 vs "visit" 1.0: a tie at exactly 0.5.
    assert classify("charge visit", threshold=0.5)[0] == "BILLING"
    assert classify("charge visit", threshold=0.5001)[0] == "UNKNOWN"


def test_an_even_three_way_split_is_below_the_default_threshold():
    # "tariff", "book" and "supervisor" each weigh 1.2, so each has a third.
    label, confidence, _ = classify("tariff book supervisor")
    assert confidence == round(1 / 3, 4) < CONFIDENCE_THRESHOLD
    assert label == "UNKNOWN"
    assert classify("tariff book supervisor", threshold=0.30)[0] == "BILLING"


def test_default_threshold_is_used_when_none_is_given(monkeypatch):
    monkeypatch.setattr(intent, "CONFIDENCE_THRESHOLD", 0.6)
    assert classify("charge visit")[0] == "UNKNOWN"


# --------------------------------------------------------------------------- #
# Ties break in declaration order: BILLING, then SCHEDULING, then ESCALATION.
# --------------------------------------------------------------------------- #
def test_ties_break_in_declaration_order():
    assert list(KEYWORD_WEIGHTS) == ["BILLING", "SCHEDULING", "ESCALATION"]
    assert classify("charge visit")[0] == "BILLING"  # 1.0 each
    assert classify("book supervisor")[0] == "SCHEDULING"  # 1.2 each
    assert classify("tariff supervisor")[0] == "BILLING"  # 1.2 each


# --------------------------------------------------------------------------- #
# The payload the supervisor's tool returns
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "query,expected_intent,expected_agent",
    [
        ("What's my balance?", "BILLING", "billing_specialist"),
        ("Book a meter reading", "SCHEDULING", "scheduling_specialist"),
        ("I want to complain to the ombudsman", "ESCALATION", "escalation_specialist"),
        ("Hi there", "UNKNOWN", "clarify"),
    ],
)
def test_payload_routes_to_the_matching_specialist(query, expected_intent, expected_agent):
    payload = classify_intent_payload(query)
    assert set(payload) == {"intent", "confidence", "recommended_agent", "reasoning"}
    assert payload["intent"] == expected_intent
    assert payload["recommended_agent"] == expected_agent
    assert 0.0 <= payload["confidence"] <= 1.0


def test_reasoning_names_the_matched_keywords():
    reasoning = classify_intent_payload("What's my balance?")["reasoning"]
    assert "'balance'" in reasoning and "billing_specialist" in reasoning


def test_json_wrapper_matches_the_payload():
    assert json.loads(classify_intent_json("Book a meter reading")) == classify_intent_payload("Book a meter reading")
