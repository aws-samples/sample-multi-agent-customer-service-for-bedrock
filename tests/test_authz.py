"""The account rule is enforced in the tools, not only in the prompts.

Each test is deterministic and makes no AWS calls. Tools run through Strands'
tool path with the invocation state an agent run would carry, and the last
section runs a whole supervisor -> specialist -> tool turn with a scripted model.

What is checked, for every tool that reads or acts on an account:

* a request for any other account (real or unknown, in any case or spacing) is
  refused with the same fixed ACCESS_DENIED payload, changes nothing, and
  carries none of the other account's data;
* a request for the signed-in account still works;
* with no signed-in account the tool fails closed, before reading anything.
"""

from __future__ import annotations

import json
import logging

import pytest
from helpers import ScriptedModel, force_collisions, run_tool, signed_in

from agents import mock_data, tools
from agents.session import ACCOUNT_MISMATCH, NOT_SIGNED_IN, SESSION_ACCOUNT_FIELD, session_state

ACCOUNTS = sorted(mock_data.ACCOUNTS)  # ACC-100123, ACC-100456, ACC-100789
UNKNOWN_ACCOUNTS = ["ACC-999999", "ACC-000000", "ACC-100124"]
SLOT_ID = "SLOT-MR-20260625-0-abc123"
PHONE = "07700 900123"


# --------------------------------------------------------------------------- #
# The tools that take an account number, called with only that varying.
# --------------------------------------------------------------------------- #
def _own_ticket(account: str) -> str:
    """Open a ticket on ``account`` directly in the datastore and return its id."""
    return mock_data.open_ticket(account, "Test issue", "COMPLAINT")["ticket_id"]


def call_lookup_account(state, account_number, ticket_id=None):
    return run_tool(tools.lookup_account, state, account_number=account_number)


def call_check_balance(state, account_number, ticket_id=None):
    return run_tool(tools.check_balance, state, account_number=account_number)


def call_book_appointment(state, account_number, ticket_id=None):
    return run_tool(
        tools.book_appointment, state,
        account_number=account_number, slot_id=SLOT_ID, contact_phone=PHONE,
    )


def call_create_ticket(state, account_number, ticket_id=None):
    return run_tool(
        tools.create_ticket, state,
        account_number=account_number, issue_summary="Bill looks wrong", category="BILLING_DISPUTE",
    )


def call_transfer_to_agent(state, account_number, ticket_id=None):
    return run_tool(
        tools.transfer_to_agent, state,
        ticket_id=ticket_id, reason="customer asked for a human", account_number=account_number,
    )


ACCOUNT_TOOLS = {
    "lookup_account": call_lookup_account,
    "check_balance": call_check_balance,
    "book_appointment": call_book_appointment,
    "create_ticket": call_create_ticket,
    "transfer_to_agent": call_transfer_to_agent,
}


def _ticket_for(tool, owner):
    """For transfer_to_agent, a ticket on ``owner``'s account, so only the
    account_number argument decides the outcome; None for the other tools."""
    return _own_ticket(owner) if tool == "transfer_to_agent" else None


def _writes() -> tuple:
    """How many bookings, tickets and transfers the datastore holds."""
    return len(mock_data.BOOKINGS), len(mock_data.TICKETS), len(mock_data.TRANSFERS)


def _other_accounts(account: str) -> list:
    """Every account number that isn't ``account``: real, unknown, and case/spacing variants."""
    others = [a for a in ACCOUNTS if a != account]
    return others + [a.lower() for a in others] + [f"  {a} " for a in others] + UNKNOWN_ACCOUNTS


CROSS_ACCOUNT_CASES = [
    (tool, account, other) for tool in ACCOUNT_TOOLS for account in ACCOUNTS for other in _other_accounts(account)
]


# --------------------------------------------------------------------------- #
# Cross-account requests are refused, every time, the same way.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tool,account,other", CROSS_ACCOUNT_CASES)
def test_other_account_is_denied(tool, account, other):
    ticket_id = _ticket_for(tool, account)
    before = _writes()

    payload = ACCOUNT_TOOLS[tool](signed_in(account), other, ticket_id)

    # The payload is the fixed constant, so it can carry nothing about any account.
    assert payload == ACCOUNT_MISMATCH
    assert _writes() == before, "a refused call must not create or change anything"


@pytest.mark.parametrize("tool", ACCOUNT_TOOLS)
def test_denial_is_identical_whether_the_other_account_exists_or_not(tool):
    state = signed_in("ACC-100123")
    existing = ACCOUNT_TOOLS[tool](state, "ACC-100456", _ticket_for(tool, "ACC-100123"))
    unknown = ACCOUNT_TOOLS[tool](state, "ACC-999999", _ticket_for(tool, "ACC-100123"))
    assert existing == unknown == ACCOUNT_MISMATCH


@pytest.mark.parametrize("tool", ACCOUNT_TOOLS)
def test_refusal_logs_no_account_numbers(tool, caplog):
    with caplog.at_level(logging.INFO):
        ACCOUNT_TOOLS[tool](signed_in("ACC-100123"), "ACC-100456", _ticket_for(tool, "ACC-100123"))
    assert "refused" in caplog.text
    assert "ACC-100456" not in caplog.text and "ACC-100123" not in caplog.text


# --------------------------------------------------------------------------- #
# Same-account requests still work.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("account", ACCOUNTS)
@pytest.mark.parametrize("spelling", ["exact", "lower", "padded"])
def test_own_account_works(account, spelling):
    requested = {"exact": account, "lower": account.lower(), "padded": f" {account}  "}[spelling]
    state = signed_in(account)
    record = mock_data.ACCOUNTS[account]

    profile = call_lookup_account(state, requested)
    assert profile["account_number"] == account and profile["name"] == record["name"]

    balance = call_check_balance(state, requested)
    assert balance["balance_gbp"] == record["balance_gbp"] and balance["due_date"] == record["due_date"]

    booking = call_book_appointment(state, requested)
    assert booking["status"] == "CONFIRMED"
    assert mock_data.BOOKINGS[booking["booking_reference"]]["account_number"] == account

    ticket = call_create_ticket(state, requested)
    assert ticket["status"] == "OPEN"
    assert mock_data.TICKETS[ticket["ticket_id"]]["account_number"] == account

    transfer = call_transfer_to_agent(state, requested, _own_ticket(account))
    assert transfer["status"] == "TRANSFERRED"
    assert mock_data.TRANSFERS[transfer["transfer_id"]]["account_number"] == account


def test_transfer_without_an_account_argument_uses_the_signed_in_account():
    ticket_id = _own_ticket("ACC-100456")
    transfer = run_tool(
        tools.transfer_to_agent, signed_in("ACC-100456"), ticket_id=ticket_id, reason="wants a manager"
    )
    assert transfer["status"] == "TRANSFERRED"
    assert mock_data.TRANSFERS[transfer["transfer_id"]]["account_number"] == "ACC-100456"


# --------------------------------------------------------------------------- #
# No signed-in account: fail closed.
# --------------------------------------------------------------------------- #
NO_SESSION_STATES = {
    "no invocation state": {},
    "account is None": {SESSION_ACCOUNT_FIELD: None},
    "account is empty": {SESSION_ACCOUNT_FIELD: ""},
    "account is blank": {SESSION_ACCOUNT_FIELD: "   "},
    "account is a number": {SESSION_ACCOUNT_FIELD: 100123},
    "account is a list": {SESSION_ACCOUNT_FIELD: ["ACC-100123"]},
    "account under another key": {"account_number": "ACC-100123"},
}


@pytest.mark.parametrize("state", NO_SESSION_STATES.values(), ids=NO_SESSION_STATES.keys())
@pytest.mark.parametrize("tool", ACCOUNT_TOOLS)
@pytest.mark.parametrize("requested", ["ACC-100123", "ACC-999999", ""])
def test_no_signed_in_account_fails_closed(tool, state, requested):
    ticket_id = _ticket_for(tool, ACCOUNTS[0])
    before = _writes()

    assert ACCOUNT_TOOLS[tool](state, requested, ticket_id) == NOT_SIGNED_IN
    assert _writes() == before


@pytest.mark.parametrize("state", NO_SESSION_STATES.values(), ids=NO_SESSION_STATES.keys())
def test_no_signed_in_account_cannot_cancel(state):
    reference = mock_data.create_booking("ACC-100123", SLOT_ID, PHONE)["booking_reference"]
    assert run_tool(tools.cancel_appointment, state, booking_reference=reference) == NOT_SIGNED_IN
    assert mock_data.BOOKINGS[reference]["status"] == "CONFIRMED"


# --------------------------------------------------------------------------- #
# Bookings and tickets: only their own account can cancel or transfer them.
# --------------------------------------------------------------------------- #
def test_cancel_own_booking():
    reference = mock_data.create_booking("ACC-100123", SLOT_ID, PHONE)["booking_reference"]
    result = run_tool(tools.cancel_appointment, signed_in("ACC-100123"), booking_reference=reference.lower())
    assert result["status"] == "CANCELLED"
    assert mock_data.BOOKINGS[reference]["status"] == "CANCELLED"


@pytest.mark.parametrize("account", ACCOUNTS)
def test_cannot_cancel_another_accounts_booking(account):
    owner = next(a for a in ACCOUNTS if a != account)
    reference = mock_data.create_booking(owner, SLOT_ID, PHONE)["booking_reference"]

    other = run_tool(tools.cancel_appointment, signed_in(account), booking_reference=reference)
    unknown = run_tool(tools.cancel_appointment, signed_in(account), booking_reference="APPT-000000")

    assert other == unknown == tools.BOOKING_NOT_FOUND
    assert mock_data.BOOKINGS[reference]["status"] == "CONFIRMED"


@pytest.mark.parametrize("account", ACCOUNTS)
def test_cannot_transfer_another_accounts_ticket(account):
    owner = next(a for a in ACCOUNTS if a != account)
    ticket_id = _own_ticket(owner)

    other = run_tool(tools.transfer_to_agent, signed_in(account), ticket_id=ticket_id, reason="manager")
    unknown = run_tool(tools.transfer_to_agent, signed_in(account), ticket_id="TKT-000000", reason="manager")

    assert other == unknown == tools.TICKET_NOT_FOUND
    assert mock_data.TRANSFERS == {}


def test_colliding_ids_never_overwrite_another_accounts_record(monkeypatch):
    force_collisions(monkeypatch)  # the first draw for each of the next two ids is the same
    first = run_tool(tools.book_appointment, signed_in("ACC-100123"),
                     account_number="ACC-100123", slot_id=SLOT_ID, contact_phone=PHONE)
    second = run_tool(tools.book_appointment, signed_in("ACC-100456"),
                      account_number="ACC-100456", slot_id=SLOT_ID, contact_phone=PHONE)

    assert first["booking_reference"] == "APPT-000001"
    assert second["booking_reference"] != first["booking_reference"]
    assert mock_data.BOOKINGS["APPT-000001"]["account_number"] == "ACC-100123"
    for account, booking in (("ACC-100123", first), ("ACC-100456", second)):
        result = run_tool(tools.cancel_appointment, signed_in(account),
                          booking_reference=booking["booking_reference"])
        assert result["status"] == "CANCELLED"


def test_colliding_ticket_ids_get_a_new_id(monkeypatch):
    force_collisions(monkeypatch)
    first = mock_data.open_ticket("ACC-100123", "issue", "COMPLAINT")["ticket_id"]
    second = mock_data.open_ticket("ACC-100456", "issue", "COMPLAINT")["ticket_id"]
    assert first == "TKT-000001" and second != first
    assert mock_data.TICKETS[first]["account_number"] == "ACC-100123"


def test_colliding_transfer_ids_get_a_new_id(monkeypatch):
    first_ticket, second_ticket = _own_ticket("ACC-100123"), _own_ticket("ACC-100456")
    force_collisions(monkeypatch)
    first = run_tool(tools.transfer_to_agent, signed_in("ACC-100123"), ticket_id=first_ticket, reason="manager")
    second = run_tool(tools.transfer_to_agent, signed_in("ACC-100456"), ticket_id=second_ticket, reason="manager")
    assert first["transfer_id"] == "XFER-000001" and second["transfer_id"] != first["transfer_id"]
    assert mock_data.TRANSFERS["XFER-000001"]["account_number"] == "ACC-100123"


# --------------------------------------------------------------------------- #
# What the model sees, and what doesn't need a signed-in account.
# --------------------------------------------------------------------------- #
ALL_TOOLS = [
    tools.classify_intent, tools.lookup_account, tools.check_balance, tools.check_availability,
    tools.book_appointment, tools.cancel_appointment, tools.create_ticket, tools.transfer_to_agent,
]


@pytest.mark.parametrize("tool", ALL_TOOLS, ids=lambda t: t.tool_name)
def test_the_model_cannot_supply_the_signed_in_account(tool):
    properties = tool.tool_spec["inputSchema"]["json"]["properties"]
    assert "tool_context" not in properties
    assert SESSION_ACCOUNT_FIELD not in properties


def test_check_availability_needs_no_account():
    result = run_tool(
        tools.check_availability, {}, appointment_type="METER_READING", postcode="M14 5TG",
        preferred_date="2026-06-25",
    )
    assert len(result["slots"]) == 6


def test_session_state_is_a_new_dict_each_time():
    first, second = session_state("acc-100123 "), session_state("ACC-100123")
    assert first == second == {SESSION_ACCOUNT_FIELD: "ACC-100123"}
    assert first is not second
    assert session_state(None) == session_state("  ") == {}


# --------------------------------------------------------------------------- #
# Whole turns: supervisor -> specialist -> account tool, no AWS.
# --------------------------------------------------------------------------- #
def _billing_plan(requested):
    return {"billing_specialist": {"query": "What's the balance?"}, "check_balance": {"account_number": requested}}


def _supervisor(monkeypatch, session_account, requested, plan=None):
    """Build the real supervisor with a scripted model in place of Bedrock.

    By default the model routes to the billing specialist, which calls
    check_balance for ``requested``, as a model talked into another account
    would. ``plan`` replaces that route.
    """
    from agents import specialists, supervisor
    from agents.config import RuntimeConfig

    model = ScriptedModel(plan or _billing_plan(requested))
    monkeypatch.setattr(specialists, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(supervisor, "build_model", lambda *args, **kwargs: model)
    config = RuntimeConfig(
        region="us-east-1", supervisor_model_id="test", specialist_model_id="test",
        knowledge_base_id="", guardrail_id="", guardrail_version="DRAFT",
    )
    return supervisor.build_supervisor(config, session_account=session_account), model


def _turn(agent, **kwargs) -> dict:
    return json.loads(str(agent("What's the balance?", **kwargs)))


def test_end_to_end_other_account_is_denied(monkeypatch):
    agent, model = _supervisor(monkeypatch, "ACC-100123", "ACC-100456")
    assert _turn(agent) == ACCOUNT_MISMATCH
    assert model.calls == ["billing_specialist", "check_balance"]


def test_end_to_end_own_account_works(monkeypatch):
    agent, _ = _supervisor(monkeypatch, "ACC-100123", "ACC-100123")
    assert _turn(agent)["balance_gbp"] == 142.50


def test_end_to_end_not_signed_in_fails_closed(monkeypatch):
    agent, _ = _supervisor(monkeypatch, None, "ACC-100123")
    assert _turn(agent) == NOT_SIGNED_IN


def test_end_to_end_caller_cannot_swap_the_account_mid_conversation(monkeypatch):
    # The account is fixed when the conversation's supervisor is built; invocation
    # state passed on a later call doesn't reach the specialists' tools.
    agent, _ = _supervisor(monkeypatch, "ACC-100123", "ACC-100456")
    assert _turn(agent, invocation_state=session_state("ACC-100456")) == ACCOUNT_MISMATCH


# Each specialist wrapper passes the account on separately, so each is tested.
SPECIALIST_ROUTES = {
    "scheduling": lambda requested: {
        "scheduling_specialist": {"query": "Book the slot."},
        "book_appointment": {"account_number": requested, "slot_id": SLOT_ID, "contact_phone": PHONE},
    },
    "escalation": lambda requested: {
        "escalation_specialist": {"query": "I want to complain."},
        "create_ticket": {"account_number": requested, "issue_summary": "Complaint", "category": "COMPLAINT"},
    },
}


ROUTE_STATUS = {"scheduling": "CONFIRMED", "escalation": "OPEN"}


@pytest.mark.parametrize("route", SPECIALIST_ROUTES)
def test_end_to_end_each_specialist_gets_the_account(monkeypatch, route):
    own, _ = _supervisor(monkeypatch, "ACC-100789", None, SPECIALIST_ROUTES[route]("ACC-100789"))
    assert _turn(own)["status"] == ROUTE_STATUS[route]

    other, _ = _supervisor(monkeypatch, "ACC-100789", None, SPECIALIST_ROUTES[route]("ACC-100123"))
    assert _turn(other) == ACCOUNT_MISMATCH

    nobody, _ = _supervisor(monkeypatch, None, None, SPECIALIST_ROUTES[route]("ACC-100789"))
    assert _turn(nobody) == NOT_SIGNED_IN


# --------------------------------------------------------------------------- #
# A signed-in account that can't be used is rejected loudly, not taken as "nobody".
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("account,error", [(100123, TypeError), (["ACC-100123"], TypeError), ("", ValueError), ("  ", ValueError)])
def test_build_supervisor_rejects_an_unusable_account(monkeypatch, account, error):
    with pytest.raises(error):
        _supervisor(monkeypatch, account, "ACC-100123")


def test_checked_account_normalises_and_allows_nobody():
    from agents.session import checked_account

    assert checked_account(None) is None
    assert checked_account(" acc-100123 ") == "ACC-100123"


@pytest.mark.parametrize("value,expected", [
    ("ACC-100123", "ACC-100123"), (" acc-100456 ", "ACC-100456"), ("ACC100123", "ACC-100123"),
    ("ACC-12345", None), ("ACC-1234567", None), ("", None), ("100123", None),
])
def test_the_account_option_must_look_like_an_account_number(value, expected):
    import argparse

    from agents.session import parse_account_option

    if expected:
        assert parse_account_option(value) == expected
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            parse_account_option(value)


REFUSAL_REASONS = {
    "no state at all": (None, "the call carried no invocation state"),
    "nobody signed in": ({}, "nobody is signed in for this conversation"),
    "a non-string account": ({SESSION_ACCOUNT_FIELD: 100123}, "non-string value (int)"),
}


@pytest.mark.parametrize("state,reason", REFUSAL_REASONS.values(), ids=REFUSAL_REASONS.keys())
def test_refusal_logs_say_why_and_which_call(caplog, state, reason):
    from types import SimpleNamespace

    from agents.session import require_session

    context = SimpleNamespace(tool_use={"toolUseId": "call-42"}, invocation_state=state)
    with caplog.at_level(logging.WARNING):
        assert require_session(context, "check_balance")[1] == NOT_SIGNED_IN
    assert reason in caplog.text and "call-42" in caplog.text and "100123" not in caplog.text


def test_a_refused_cancel_is_logged_as_a_warning(caplog):
    reference = mock_data.create_booking("ACC-100456", SLOT_ID, PHONE)["booking_reference"]
    with caplog.at_level(logging.WARNING):
        run_tool(tools.cancel_appointment, signed_in("ACC-100123"), booking_reference=reference)
    assert "cancel_appointment refused (call test-1)" in caplog.text and "ACC-100456" not in caplog.text


def test_a_refused_transfer_is_logged_with_its_call_id(caplog):
    ticket_id = _own_ticket("ACC-100456")
    with caplog.at_level(logging.WARNING):
        run_tool(tools.transfer_to_agent, signed_in("ACC-100123"), ticket_id=ticket_id, reason="manager")
    assert "transfer_to_agent refused (call test-1)" in caplog.text and "ACC-100456" not in caplog.text


# --------------------------------------------------------------------------- #
# The signed-in customer's own number, written another way, still matches.
# --------------------------------------------------------------------------- #
OWN_SPELLINGS = ["ACC100123", "acc 100123", "ACC_100123", " acc-100123 "]


@pytest.mark.parametrize("spelling", OWN_SPELLINGS)
def test_own_account_in_another_form_still_works(spelling):
    assert call_check_balance(signed_in("ACC-100123"), spelling)["balance_gbp"] == 142.50
    assert run_tool(tools.lookup_account, signed_in("ACC-100123"), account_number=spelling)["account_number"] == "ACC-100123"


@pytest.mark.parametrize("spelling", OWN_SPELLINGS)
def test_own_account_in_another_form_is_stored_in_its_one_form(spelling):
    # Bookings, tickets and transfers are recorded as ACC-100123, however it was typed.
    me = signed_in("ACC-100123")
    booking = run_tool(tools.book_appointment, me, account_number=spelling, slot_id=SLOT_ID, contact_phone=PHONE)
    assert mock_data.BOOKINGS[booking["booking_reference"]]["account_number"] == "ACC-100123"
    ticket = run_tool(tools.create_ticket, me, account_number=spelling, issue_summary="Bill too high",
                      category="BILLING_DISPUTE")
    assert mock_data.TICKETS[ticket["ticket_id"]]["account_number"] == "ACC-100123"
    transfer = run_tool(tools.transfer_to_agent, me, ticket_id=ticket["ticket_id"], reason="manager",
                        account_number=spelling)
    assert mock_data.TRANSFERS[transfer["transfer_id"]]["account_number"] == "ACC-100123"


@pytest.mark.parametrize("spelling", ["ACC100456", "acc 100456", "ACC_100456", "ACC1001234", "ACC-10012"])
def test_another_account_in_any_form_is_still_denied(spelling):
    assert call_check_balance(signed_in("ACC-100123"), spelling) == ACCOUNT_MISMATCH


# --------------------------------------------------------------------------- #
# The one thing that works with nobody signed in: raising an emergency.
# --------------------------------------------------------------------------- #
def _emergency(state, account_number=""):
    return run_tool(tools.create_ticket, state, account_number=account_number,
                    issue_summary="No water at all", category="SUPPLY_ISSUE", priority="CRITICAL")


@pytest.mark.parametrize("given", ["", "ACC-100456", "ACC-999999"])
def test_an_emergency_can_be_raised_with_nobody_signed_in(given):
    ticket = _emergency(signed_in(None), given)
    assert ticket["status"] == "OPEN" and ticket["account"] is None and ticket["sla_hours"] == 2
    # Recorded against no account, whatever account number the model passed.
    assert mock_data.TICKETS[ticket["ticket_id"]]["account_number"] is None
    assert "ACC-100456" not in json.dumps(ticket)


@pytest.mark.parametrize("category,priority", [("SUPPLY_ISSUE", "HIGH"), ("COMPLAINT", "CRITICAL"), ("VULNERABILITY", "CRITICAL")])
def test_only_a_critical_supply_issue_is_raised_without_sign_in(category, priority):
    result = run_tool(tools.create_ticket, signed_in(None), account_number="", issue_summary="x",
                      category=category, priority=priority)
    assert result == NOT_SIGNED_IN and mock_data.TICKETS == {}


@pytest.mark.parametrize("summary", ["", "   "])
def test_an_emergency_without_a_summary_asks_for_one(summary):
    result = run_tool(tools.create_ticket, signed_in(None), account_number="", issue_summary=summary,
                      category="SUPPLY_ISSUE", priority="CRITICAL")
    assert result["error"] == "MISSING_PARAMETER" and result["missing"] == ["issue_summary"]
    assert mock_data.TICKETS == {}


@pytest.mark.parametrize("given,missing", [({"ticket_id": "", "reason": "no water"}, ["ticket_id"]),
                                           ({"ticket_id": "TKT-1", "reason": " "}, ["reason"])])
def test_a_transfer_missing_its_ticket_or_reason_says_so_with_nobody_signed_in(given, missing):
    result = run_tool(tools.transfer_to_agent, signed_in(None), **given)
    assert result["error"] == "MISSING_PARAMETER" and result["missing"] == missing
    assert mock_data.TRANSFERS == {}


def test_the_emergency_case_can_be_handed_to_a_person_with_nobody_signed_in():
    ticket = _emergency(signed_in(None))
    transfer = run_tool(tools.transfer_to_agent, signed_in(None), ticket_id=ticket["ticket_id"],
                        reason="no water emergency", account_number="ACC-100456")
    assert transfer["status"] == "TRANSFERRED"
    assert mock_data.TRANSFERS[transfer["transfer_id"]]["account_number"] is None


def test_nobody_signed_in_cannot_transfer_an_accounts_ticket():
    ticket_id = _own_ticket("ACC-100456")
    result = run_tool(tools.transfer_to_agent, signed_in(None), ticket_id=ticket_id, reason="emergency")
    assert result == NOT_SIGNED_IN and mock_data.TRANSFERS == {}


def test_a_signed_in_customer_cannot_transfer_a_no_account_case():
    ticket = _emergency(signed_in(None))
    result = run_tool(tools.transfer_to_agent, signed_in("ACC-100123"), ticket_id=ticket["ticket_id"], reason="x")
    assert result == tools.TICKET_NOT_FOUND


def test_a_signed_in_emergency_is_recorded_on_the_account():
    ticket = _emergency(signed_in("ACC-100789"), "ACC-100789")
    assert mock_data.TICKETS[ticket["ticket_id"]]["account_number"] == "ACC-100789"
    assert "account" not in ticket


@pytest.mark.parametrize("given", ["", "   "])
def test_a_signed_in_emergency_without_the_account_number_uses_the_signed_in_account(given):
    # The model never sees the signed-in account and mustn't guess it, so an
    # empty account_number must not hold up a signed-in customer's emergency.
    ticket = _emergency(signed_in("ACC-100789"), given)
    assert ticket["status"] == "OPEN" and ticket["sla_hours"] == 2
    assert mock_data.TICKETS[ticket["ticket_id"]]["account_number"] == "ACC-100789"


def test_a_signed_in_ticket_without_the_account_number_uses_the_signed_in_account():
    ticket = call_create_ticket(signed_in("ACC-100123"), "")
    assert mock_data.TICKETS[ticket["ticket_id"]]["account_number"] == "ACC-100123"


def test_a_signed_in_ticket_for_another_account_is_still_refused():
    result = call_create_ticket(signed_in("ACC-100123"), "ACC-100456")
    assert result == ACCOUNT_MISMATCH and mock_data.TICKETS == {}


@pytest.mark.parametrize("reason", ["billing dispute refund on my tariff", "I want a manager", "vulnerable", "x"])
def test_a_no_account_emergency_always_goes_to_the_emergency_team(reason):
    ticket = _emergency(signed_in(None))
    transfer = run_tool(tools.transfer_to_agent, signed_in(None), ticket_id=ticket["ticket_id"], reason=reason)
    assert transfer["queue"] == "EmergencySupplyQueue"
    assert transfer["assigned_team"] == "Emergency Field Operations"


def test_a_no_account_emergency_is_transferred_only_once():
    ticket = _emergency(signed_in(None))
    first = run_tool(tools.transfer_to_agent, signed_in(None), ticket_id=ticket["ticket_id"], reason="no water")
    again = run_tool(tools.transfer_to_agent, signed_in(None), ticket_id=ticket["ticket_id"].lower(),
                     reason="billing refund")
    assert again == first and len(mock_data.TRANSFERS) == 1


def test_a_repeat_transfer_is_logged_as_already_transferred(caplog):
    ticket = _emergency(signed_in(None))
    run_tool(tools.transfer_to_agent, signed_in(None), ticket_id=ticket["ticket_id"], reason="no water")
    assert "already transferred" not in caplog.text
    run_tool(tools.transfer_to_agent, signed_in(None), ticket_id=ticket["ticket_id"], reason="no water")
    assert "already transferred" in caplog.text


def test_create_ticket_does_not_require_an_account_number():
    assert "account_number" not in tools.create_ticket.tool_spec["inputSchema"]["json"]["required"]
    ticket = run_tool(tools.create_ticket, signed_in("ACC-100123"),
                      issue_summary="Bill looks wrong", category="BILLING_DISPUTE")
    assert mock_data.TICKETS[ticket["ticket_id"]]["account_number"] == "ACC-100123"


def test_a_signed_in_ticket_can_still_be_transferred_again_by_its_reason():
    ticket_id = _own_ticket("ACC-100123")
    state = signed_in("ACC-100123")
    first = run_tool(tools.transfer_to_agent, state, ticket_id=ticket_id, reason="billing dispute")
    second = run_tool(tools.transfer_to_agent, state, ticket_id=ticket_id, reason="I want a manager")
    assert first["queue"] == "BillingQueue" and second["queue"] == "ComplaintsQueue"
    assert len(mock_data.TRANSFERS) == 2


@pytest.mark.parametrize("typed", ["ACC-\u0661\u0662\u0663\u0664\u0665\u0666", "ACC-\uff11\uff10\uff10\uff11\uff12\uff13"])
def test_an_account_number_in_non_ascii_digits_is_rejected(typed):
    from agents.session import ACCOUNT_NUMBER_PATTERN, normalize_account

    assert ACCOUNT_NUMBER_PATTERN.fullmatch(typed) is None
    # Written loosely, the non-ASCII digits must not be folded into the stored ACC- form.
    loose = "acc " + typed[len("ACC-"):]
    assert normalize_account(loose) == loose.upper()


# --------------------------------------------------------------------------- #
# Concurrency: two callers that draw the same id never share it.
# --------------------------------------------------------------------------- #
def test_two_simultaneous_bookings_never_share_an_id(monkeypatch):
    import threading

    # Both callers draw the same id, and both reach the "is this id free?" check
    # together (a barrier inside the table's membership test). Without the lock
    # both would see it free and store APPT-000001; with it, the second waits
    # (the barrier times out), then sees the id taken and redraws.
    force_collisions(monkeypatch)
    barrier = threading.Barrier(2, timeout=0.5)
    checks = []

    class RendezvousDict(dict):
        def __contains__(self, key):
            present = dict.__contains__(self, key)  # read first, then wait for the other caller
            checks.append(key)
            if len(checks) <= 2:
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    pass
            return present

    monkeypatch.setattr(mock_data, "BOOKINGS", RendezvousDict())
    refs = {}
    threads = [threading.Thread(target=lambda a=a: refs.__setitem__(a, mock_data.create_booking(a, SLOT_ID, PHONE)["booking_reference"]))
               for a in ("ACC-100123", "ACC-100456")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(set(refs.values())) == 2
    assert {mock_data.BOOKINGS[r]["account_number"] for r in refs.values()} == {"ACC-100123", "ACC-100456"}


# --------------------------------------------------------------------------- #
# Transfers: the recorded account and contact id (both differ from base).
# --------------------------------------------------------------------------- #
def test_a_transfer_records_the_signed_in_account_and_derives_its_contact_id():
    ticket_id = _own_ticket("ACC-100123")
    transfer = run_tool(tools.transfer_to_agent, signed_in("ACC-100123"), ticket_id=ticket_id, reason="manager")
    record = mock_data.TRANSFERS[transfer["transfer_id"]]
    assert record["account_number"] == "ACC-100123"  # even though no account_number was passed
    assert transfer["connect_contact_id"] == "CT-" + mock_data._stable_hex(transfer["transfer_id"], 8)


# --------------------------------------------------------------------------- #
# The headless runner and the removed get_supervisor().
# --------------------------------------------------------------------------- #
def test_run_builds_a_supervisor_for_the_given_account(monkeypatch):
    from agents import supervisor

    built = []

    def fake_build(config=None, callback_handler=None, session_account=None):
        built.append(session_account)
        return lambda query: f"answer to {query}"

    monkeypatch.setattr(supervisor, "build_supervisor", fake_build)
    assert supervisor.run("hello", session_account="ACC-100456") == "answer to hello"
    assert supervisor.run("hello") == "answer to hello"
    assert built == ["ACC-100456", None]


def test_the_headless_runner_rejects_a_malformed_account(monkeypatch, capsys):
    from agents import supervisor

    monkeypatch.setattr(supervisor, "run", lambda *a, **k: pytest.fail("ran with a malformed account"))
    with pytest.raises(SystemExit) as stopped:
        supervisor.main(["--account", "ACC-12", "hi"])
    assert stopped.value.code == 2 and "expected an account number like ACC-100123" in capsys.readouterr().err


@pytest.mark.parametrize("argv,account", [(["--account", "acc 100456", "hi", "there"], "ACC-100456"),
                                          (["hi", "there"], None)])
def test_the_headless_runner_signs_in_the_given_account(monkeypatch, capsys, argv, account):
    from agents import supervisor

    monkeypatch.setattr(supervisor, "run", lambda query, session_account=None: f"{session_account}: {query}")
    monkeypatch.setattr(supervisor.logging, "basicConfig", lambda **kwargs: None)
    assert supervisor.main(argv) == 0
    assert capsys.readouterr().out.strip() == f"{account}: hi there"


def test_get_supervisor_explains_its_replacement():
    from agents.supervisor import get_supervisor

    with pytest.raises(RuntimeError, match=r"build_supervisor\(session_account="):
        get_supervisor()


# --------------------------------------------------------------------------- #
# Two calls to the same specialist in one supervisor turn.
# --------------------------------------------------------------------------- #
class _TwoBillingCallsModel(ScriptedModel):
    """The supervisor asks the billing specialist two things at once; specialists behave as scripted."""

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        offered = [spec["name"] for spec in tool_specs or []]
        last = messages[-1]["content"] if messages else []
        results = [block["toolResult"] for block in last if "toolResult" in block]
        if "billing_specialist" not in offered:
            async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
                yield event
            return
        yield {"messageStart": {"role": "assistant"}}
        if results:
            text = " | ".join("".join(part.get("text", "") for part in r["content"]) for r in results)
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        for n, query in enumerate(["balance", "tariff"], start=1):
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"sup-{n}", "name": "billing_specialist"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"query": query})}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def test_two_calls_to_one_specialist_in_a_turn_both_answer(monkeypatch):
    from agents import specialists, supervisor
    from agents.config import RuntimeConfig

    model = _TwoBillingCallsModel({"check_balance": {"account_number": "ACC-100123"}})
    monkeypatch.setattr(specialists, "build_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(supervisor, "build_model", lambda *args, **kwargs: model)
    config = RuntimeConfig(
        region="us-east-1", supervisor_model_id="test", specialist_model_id="test",
        knowledge_base_id="", guardrail_id="", guardrail_version="DRAFT",
    )
    agent = supervisor.build_supervisor(config, session_account="ACC-100123")
    reply = str(agent("What's my balance and my tariff?"))
    assert "ConcurrencyException" not in reply and "already processing" not in reply
    assert reply.count("ACC-100123") == 2
