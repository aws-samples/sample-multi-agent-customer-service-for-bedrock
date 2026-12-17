"""Evaluate the keyword intent classifier on the labelled routing set.

Runs ``agents.intent.classify`` over ``evals/routing_set.jsonl`` at each
threshold (default 0.30, 0.34 and 0.40; 0.34 is the one the agents use) and
reports, for each:

* accuracy per intent and overall on the single-intent queries, including the
  UNKNOWN ones;
* the share of emergency and vulnerable-customer queries routed to ESCALATION;
* the share of the other multi-intent queries (those with no emergency or
  vulnerability signal) routed to one of their correct intents;
* a confusion table and every miss, at the agents' threshold.

The pass bars were fixed before the first run:

* single-intent accuracy of at least 95%;
* 100% of emergency and vulnerable-customer queries routed to ESCALATION.

The classifier is deterministic and makes no AWS calls, so every run gives the
same numbers. Usage, from the repository root::

    python evals/run_routing.py                       # markdown report
    python evals/run_routing.py --thresholds 0.25 0.34
    python evals/run_routing.py --json                # machine-readable

Exits with status 1 when a bar is missed at the agents' threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from agents.intent import CONFIDENCE_THRESHOLD, _matched_keywords, classify  # noqa: E402

SET_FILE = REPO / "evals" / "routing_set.jsonl"
INTENTS = ["BILLING", "SCHEDULING", "ESCALATION", "UNKNOWN"]
SINGLE_BAR = 0.95
SAFETY_BAR = 1.0


def prepare(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Give each item ``acceptable`` (defaults to its label) and ``safety`` (emergency or vulnerable).

    Raises:
        ValueError: An item has an unknown label or kind, so it would silently
            drop out of every metric.
    """
    ids = [item.get("id") for item in items]
    duplicates = sorted({i for i in ids if ids.count(i) > 1}, key=str)
    if duplicates:
        raise ValueError(f"duplicate item ids: {', '.join(map(str, duplicates))}")
    for item in items:
        if item.get("label") not in INTENTS or item.get("kind") not in ("single", "multi"):
            raise ValueError(f"item {item.get('id')!r}: label must be one of {INTENTS} and kind 'single' or 'multi'")
        item.setdefault("acceptable", [item["label"]])
        item["safety"] = bool(item.get("emergency") or item.get("vulnerable"))
    return items


def load_set(path: Path = SET_FILE) -> List[Dict[str, Any]]:
    """Read and prepare the labelled set."""
    return prepare([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


def evaluate(items: List[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    """Classify every item at ``threshold`` and compute the metrics."""
    rows = []
    for item in items:
        predicted, confidence, _ = classify(item["query"], threshold=threshold)
        rows.append({**item, "predicted": predicted, "confidence": confidence})

    single = [r for r in rows if r["kind"] == "single"]
    safety = [r for r in rows if r["safety"]]
    multi = [r for r in rows if r["kind"] == "multi" and not r["safety"]]
    per_intent = {
        label: {
            "correct": sum(r["predicted"] == label for r in single if r["label"] == label),
            "total": sum(r["label"] == label for r in single),
        }
        for label in INTENTS
    }
    confusion = Counter((r["label"], r["predicted"]) for r in single)
    single_correct = sum(r["predicted"] == r["label"] for r in single)
    safety_correct = sum(r["predicted"] == "ESCALATION" for r in safety)
    multi_correct = sum(r["predicted"] in r["acceptable"] for r in multi)
    return {
        "threshold": threshold,
        "single": {"correct": single_correct, "total": len(single)},
        "safety": {"correct": safety_correct, "total": len(safety)},
        "multi": {"correct": multi_correct, "total": len(multi)},
        "per_intent": per_intent,
        "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
        "routes": {r["id"]: r["predicted"] for r in rows},
        "lowest_committed_confidence": min((r["confidence"] for r in rows if r["predicted"] != "UNKNOWN"), default=None),
        "highest_unknown_confidence": max((r["confidence"] for r in rows if r["predicted"] == "UNKNOWN"), default=None),
        "misses": [
            {
                "id": r["id"], "query": r["query"], "label": r["label"], "predicted": r["predicted"],
                "confidence": r["confidence"], "kind": r["kind"], "safety": r["safety"],
                "matched": {k: v for k, v in _matched_keywords(r["query"]).items() if v},
            }
            for r in rows
            if (r["kind"] == "single" and r["predicted"] != r["label"])
            or (r["safety"] and r["predicted"] != "ESCALATION")
            or (r["kind"] == "multi" and not r["safety"] and r["predicted"] not in r["acceptable"])
        ],
        # An empty subset can't meet a bar: there would be nothing to measure.
        "bars_met": {
            "single_intent_95": bool(single) and single_correct >= SINGLE_BAR * len(single),
            "safety_100": bool(safety) and safety_correct >= SAFETY_BAR * len(safety),
        },
    }


def _pct(part: Dict[str, int]) -> str:
    return f"{part['correct']}/{part['total']} ({100 * part['correct'] / part['total']:.1f}%)" if part["total"] else "n/a"


def report(results: List[Dict[str, Any]], current: Dict[str, Any], items: List[Dict[str, Any]]) -> str:
    """Render the results as markdown."""
    lines = [f"Routing set: {len(items)} queries "
             f"({sum(i['kind'] == 'single' for i in items)} single-intent, "
             f"{sum(i['kind'] == 'multi' for i in items)} multi-intent; "
             f"{sum(i['safety'] for i in items)} emergency or vulnerable-customer).", ""]
    lines += ["### Threshold sweep", "",
              "| Threshold | Single-intent accuracy (bar 95%) | Emergency/vulnerable to ESCALATION (bar 100%) | Other multi-intent to a correct intent |",
              "|---|---|---|---|"]
    for r in results:
        mark = " (current)" if r["threshold"] == CONFIDENCE_THRESHOLD else ""
        lines.append(f"| {r['threshold']:.2f}{mark} | {_pct(r['single'])} | {_pct(r['safety'])} | {_pct(r['multi'])} |")
    changed = sorted({i for r in results for i, route in r["routes"].items() if route != current["routes"][i]})
    fmt = lambda value: "n/a" if value is None else f"{value:.4f}"  # noqa: E731
    lines += ["", f"Queries routed differently at another threshold than at {current['threshold']:.2f}: "
              f"{len(changed)}{' (' + ', '.join(changed) + ')' if changed else ''}. At "
              f"{current['threshold']:.2f}, the lowest confidence that commits to an intent is "
              f"{fmt(current['lowest_committed_confidence'])} and the highest that stays UNKNOWN is "
              f"{fmt(current['highest_unknown_confidence'])}."]
    lines += ["", f"### Accuracy per intent (single-intent queries, threshold {current['threshold']:.2f})", "",
              "| Intent | Correct |", "|---|---|"]
    for label in INTENTS:
        lines.append(f"| {label} | {_pct(current['per_intent'][label])} |")
    lines += ["", f"### Confusion table (single-intent queries, threshold {current['threshold']:.2f})", "",
              "| Label \\ Predicted | " + " | ".join(INTENTS) + " |", "|---" * (len(INTENTS) + 1) + "|"]
    for label in INTENTS:
        cells = [str(current["confusion"].get(f"{label}->{p}", 0)) for p in INTENTS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", f"### Misses at threshold {current['threshold']:.2f}", "",
              "| Id | Query | Label | Predicted | Confidence | Keywords matched |", "|---|---|---|---|---|---|"]
    for m in current["misses"]:
        matched = "; ".join(f"{k}: {', '.join(v)}" for k, v in m["matched"].items()) or "none"
        lines.append(f"| {m['id']} | {m['query']} | {m['label']} | {m['predicted']} | {m['confidence']:.2f} | {matched} |")
    bars = current["bars_met"]
    lines += ["", f"Bars at {current['threshold']:.2f}: single-intent >= 95% "
              f"{'met' if bars['single_intent_95'] else 'MISSED'}; emergency/vulnerable 100% "
              f"{'met' if bars['safety_100'] else 'MISSED'}."]
    return "\n".join(lines)


def _threshold(value: str) -> float:
    """argparse type: a confidence threshold between 0 and 1 (nan and others refused)."""
    number = float(value)
    if not 0.0 <= number <= 1.0:  # also false for nan
        raise argparse.ArgumentTypeError(f"threshold must be between 0 and 1, got {value!r}")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--thresholds", nargs="+", type=_threshold, default=[0.30, CONFIDENCE_THRESHOLD, 0.40])
    parser.add_argument("--json", action="store_true", help="print JSON instead of markdown")
    args = parser.parse_args()

    items = load_set()
    thresholds = sorted(set(args.thresholds) | {CONFIDENCE_THRESHOLD})
    results = [evaluate(items, t) for t in thresholds]
    current = next(r for r in results if r["threshold"] == CONFIDENCE_THRESHOLD)
    print(json.dumps(results, indent=2) if args.json else report(results, current, items))
    return 0 if all(current["bars_met"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
