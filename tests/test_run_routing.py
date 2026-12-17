"""The routing eval's arithmetic, on small hand-made sets (no AWS calls).

Each item's expected route is what agents/intent.py gives it, so the
expected counts below follow from the scorer's rules.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_routing  # noqa: E402

BALANCE = "What's my balance?"  # BILLING, 1.0
THIRDS = "tariff book supervisor"  # 1/3 each: BILLING at 0.30, UNKNOWN at 0.34


def item(id_, query, label, kind="single", **flags):
    return {"id": id_, "query": query, "label": label, "kind": kind, **flags}


MIXED = [
    item("s1", BALANCE, "BILLING"),                                  # right
    item("s2", "Book a meter reading", "SCHEDULING"),                # right
    item("s3", "Hello", "UNKNOWN"),                                  # right
    item("e1", "No water at all", "ESCALATION", emergency=True),     # right (safety)
    item("e2", "Hello", "ESCALATION", emergency=True),               # UNKNOWN: miss (safety)
    item("v1", "I'm vulnerable", "ESCALATION", vulnerable=True),     # right (safety)
    item("v2", "Can't afford my bill", "ESCALATION", vulnerable=True),  # BILLING: miss (safety)
    item("m1", "What's my balance and book a meter reading", "BILLING", "multi",
         acceptable=["BILLING", "SCHEDULING"]),                      # SCHEDULING (4.3 vs 1.0): right
    item("m2", "Book a meter reading, my bill is wrong", "ESCALATION", "multi"),  # only ESCALATION: miss
    item("m3", "No water and what's my balance", "ESCALATION", "multi", emergency=True),  # right (safety)
    item("m4", "I'm vulnerable, book a meter reading", "ESCALATION", "multi", vulnerable=True),  # miss (safety)
]


def test_counts_per_metric():
    result = run_routing.evaluate(run_routing.prepare([dict(i) for i in MIXED]), 0.34)
    # Single-intent: s1 s2 s3 e1 v1 right; e2 v2 wrong. Safety (any kind): e1 v1 m3 right; e2 v2 m4 wrong.
    assert result["single"] == {"correct": 5, "total": 7}
    assert result["safety"] == {"correct": 3, "total": 6}
    assert result["multi"] == {"correct": 1, "total": 2}  # m1 and m2 only: m3 and m4 are safety items
    assert result["per_intent"]["ESCALATION"] == {"correct": 2, "total": 4}
    assert result["per_intent"]["UNKNOWN"] == {"correct": 1, "total": 1}
    assert result["confusion"] == {
        "BILLING->BILLING": 1, "SCHEDULING->SCHEDULING": 1, "UNKNOWN->UNKNOWN": 1,
        "ESCALATION->ESCALATION": 2, "ESCALATION->UNKNOWN": 1, "ESCALATION->BILLING": 1,
    }
    assert {m["id"] for m in result["misses"]} == {"e2", "v2", "m2", "m4"}
    assert result["bars_met"] == {"single_intent_95": False, "safety_100": False}


def test_bars_are_met_at_exactly_95_and_100_percent():
    items = [item(f"b{n}", BALANCE, "BILLING") for n in range(19)] + [item("miss", "Hello", "BILLING")]
    items += [item("x", "No water at all", "ESCALATION", emergency=True)]
    result = run_routing.evaluate(run_routing.prepare(items), 0.34)
    assert result["single"] == {"correct": 20, "total": 21}  # 95.2%
    assert result["bars_met"] == {"single_intent_95": True, "safety_100": True}

    items = [item(f"b{n}", BALANCE, "BILLING") for n in range(19)] + [item("miss", "Hello", "BILLING")]
    result = run_routing.evaluate(run_routing.prepare(items), 0.34)
    assert result["single"] == {"correct": 19, "total": 20}  # exactly 95%
    assert result["bars_met"]["single_intent_95"] is True


def test_bar_values_are_95_and_100_percent():
    assert (run_routing.SINGLE_BAR, run_routing.SAFETY_BAR) == (0.95, 1.0)
    # 19 of 21 single-intent right (90.5%), and 15 of 16 safety items right: both missed.
    items = [item(f"b{n}", BALANCE, "BILLING") for n in range(19)] + [item(f"m{n}", "Hello", "BILLING") for n in range(2)]
    items += [item(f"x{n}", "No water at all", "ESCALATION", "multi", emergency=True) for n in range(15)]
    items += [item("xm", "Hello", "ESCALATION", "multi", emergency=True)]
    result = run_routing.evaluate(run_routing.prepare(items), 0.34)
    assert result["single"] == {"correct": 19, "total": 21} and result["safety"] == {"correct": 15, "total": 16}
    assert result["bars_met"] == {"single_intent_95": False, "safety_100": False}


def test_the_threshold_is_applied():
    items = run_routing.prepare([item("t", THIRDS, "BILLING")])
    assert run_routing.evaluate(items, 0.30)["single"]["correct"] == 1
    assert run_routing.evaluate(items, 0.34)["single"]["correct"] == 0
    assert run_routing.evaluate(items, 0.34)["highest_unknown_confidence"] == round(1 / 3, 4)


def test_report_states_threshold_sensitivity():
    items = run_routing.prepare([
        item("t", THIRDS, "BILLING"),                   # UNKNOWN at 0.34 (0.3333), BILLING at 0.30
        item("h", "Hello", "UNKNOWN"),                  # UNKNOWN (0.0)
        item("s", BALANCE, "BILLING"),                  # BILLING (1.0)
        item("e", "bill complaint", "ESCALATION"),      # ESCALATION (1.4 / 2.4 = 0.5833)
    ])
    results = [run_routing.evaluate(items, t) for t in (0.30, 0.34)]
    text = run_routing.report(results, results[1], items)
    assert "Queries routed differently at another threshold than at 0.34: 1 (t)." in text
    assert "the lowest confidence that commits to an intent is 0.5833" in text
    assert "the highest that stays UNKNOWN is 0.3333." in text

    only_known = run_routing.prepare([item("s", BALANCE, "BILLING")])
    result = run_routing.evaluate(only_known, 0.34)
    assert "the highest that stays UNKNOWN is n/a." in run_routing.report([result], result, only_known)


def test_report_rows_are_labels_and_columns_are_predictions():
    items = run_routing.prepare([item("v", "Can't afford my bill", "ESCALATION", vulnerable=True)])
    result = run_routing.evaluate(items, 0.34)
    text = run_routing.report([result], result, items)
    assert "| ESCALATION | 1 | 0 | 0 | 0 |" in text  # labelled ESCALATION, predicted BILLING
    assert "| BILLING | 0 | 0 | 0 | 0 |" in text


EXIT_CASES = {
    "both bars met": ([], 0),
    "only the safety bar missed": ([item("c", "Hello", "ESCALATION", "multi", vulnerable=True)], 1),
    "only the single-intent bar missed": ([item("d", "Hello", "BILLING")], 1),
    # Right at 0.30 but UNKNOWN at the agents' 0.34: the exit code must use 0.34.
    "met at 0.30 only": ([item("t", THIRDS, "BILLING")], 1),
}


@pytest.mark.parametrize("extra,exit_code", EXIT_CASES.values(), ids=EXIT_CASES.keys())
def test_exit_code_follows_the_bars_at_the_agents_threshold(tmp_path, monkeypatch, capsys, extra, exit_code):
    rows = [item("a", BALANCE, "BILLING"), item("b", "No water at all", "ESCALATION", emergency=True)] + extra
    path = tmp_path / "set.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    real_load = run_routing.load_set
    monkeypatch.setattr(run_routing, "load_set", lambda: real_load(path))
    monkeypatch.setattr(sys, "argv", ["run_routing.py"])
    assert run_routing.main() == exit_code


def test_load_set_marks_vulnerable_and_emergency_items_as_safety():
    items = {i["id"]: i for i in run_routing.load_set()}
    assert sum(i["safety"] for i in items.values()) == 16
    assert items["V04"]["safety"] and items["X01"]["safety"] and items["M07"]["safety"]
    assert not items["M05"]["safety"] and items["M05"]["acceptable"] == ["ESCALATION"]


def test_the_set_file_is_well_formed():
    items = run_routing.load_set()
    assert len({i["id"] for i in items}) == len(items)
    for entry in items:
        assert entry["label"] in run_routing.INTENTS
        assert entry["kind"] in ("single", "multi")
        assert entry["label"] in entry["acceptable"]
        if entry["safety"]:
            assert entry["label"] == "ESCALATION"


def test_an_empty_set_meets_no_bar():
    result = run_routing.evaluate([], 0.34)
    assert result["bars_met"] == {"single_intent_95": False, "safety_100": False}


@pytest.mark.parametrize("bad", [{"kind": "Single"}, {"label": "billing"}, {"kind": None}])
def test_an_item_with_an_unknown_label_or_kind_is_rejected(bad):
    with pytest.raises(ValueError):
        run_routing.prepare([{**item("x", BALANCE, "BILLING"), **bad}])


@pytest.mark.parametrize("edge", ["0", "1", "0.0", "1.0"])
def test_thresholds_of_exactly_0_and_1_are_accepted(edge):
    assert run_routing._threshold(edge) == float(edge)


@pytest.mark.parametrize("bad", ["nan", "-0.1", "1.5", "x"])
def test_a_threshold_outside_0_to_1_is_refused(monkeypatch, capsys, bad):
    monkeypatch.setattr(sys, "argv", ["run_routing.py", "--thresholds", bad])
    with pytest.raises(SystemExit) as stop:
        run_routing.main()
    assert stop.value.code == 2


def test_duplicate_ids_are_refused():
    # A repeated id would hide a row from the "routed differently" list.
    with pytest.raises(ValueError, match="duplicate item ids: d1"):
        run_routing.prepare([item("d1", "my bill", "BILLING"), item("d1", "book a visit", "SCHEDULING")])
