"""Strands ``@tool`` functions for the customer-service specialists.

These replace the original Bedrock action-group Lambda handlers. The business
logic is unchanged — each tool delegates to the deterministic in-memory
datastore in :mod:`agents.mock_data` (and the keyword classifier in
:mod:`agents.intent`) — but the interface is now a decorated Python function
that Strands exposes to the model via its docstring and type hints, and the
tools run **in process** rather than as separate Lambdas.

Tools return plain dictionaries; Strands serialises them into the tool-result
content automatically. Validation/error payloads follow the original contract,
except that the unknown-account payload no longer lists the sample accounts.

**Account access is enforced here, not only in the prompts.** Every tool that
reads or acts on an account takes the signed-in account from the conversation's
invocation state (:mod:`agents.session`), never from the model's arguments, and
refuses any other account with an ``ACCESS_DENIED`` payload. Bookings and
tickets can only be cancelled or transferred by the account they belong to.
With no signed-in account these tools fail closed, with one exception: an
emergency (``create_ticket`` with category SUPPLY_ISSUE and priority CRITICAL)
is still raised, against no account, and can be handed to a person with
``transfer_to_agent``. Safety comes before sign-in, and no account is read.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from strands import ToolContext, tool

from agents import mock_data
from agents.intent import classify_intent_payload
from agents.session import authorize_account, call_id, require_session, session_account

logger: logging.Logger = logging.getLogger(__name__)

# Same reply for a reference that doesn't exist and one that belongs to another
# account, so neither reveals whether another customer's booking or ticket exists.
BOOKING_NOT_FOUND: Dict[str, str] = {
    "error": "BOOKING_NOT_FOUND",
    "message": "No booking with that reference was found on your account.",
}
TICKET_NOT_FOUND: Dict[str, str] = {
    "error": "TICKET_NOT_FOUND",
    "message": "No ticket with that id was found on your account.",
}


def _account_not_found(account_number: str) -> Dict[str, Any]:
    """Build a consistent payload for an unknown account.

    It names no other accounts, so a wrong or guessed number reveals nothing
    about which accounts exist. The sample accounts are listed in README.md and
    docs/testing-guide.md.
    """
    return {
        "error": "ACCOUNT_NOT_FOUND",
        "account_number": account_number,
        "message": (
            f"No account was found matching '{account_number}'. Please confirm "
            "the account number, which has the format ACC-NNNNNN."
        ),
    }


# --------------------------------------------------------------------------- #
# Supervisor tool: intent classification
# --------------------------------------------------------------------------- #
@tool
def classify_intent(query: str) -> Dict[str, Any]:
    """Classify a customer's free-text query into one of BILLING, SCHEDULING,
    ESCALATION or UNKNOWN using a keyword/heuristic scorer.

    Returns the intent, a 0..1 confidence, the recommended specialist and a short
    reasoning string. A normalised top score below 0.34 yields UNKNOWN.

    Args:
        query: The customer's raw question or request to classify.

    Returns:
        A dict with ``intent``, ``confidence``, ``recommended_agent`` and
        ``reasoning``.
    """
    return classify_intent_payload(query)


# --------------------------------------------------------------------------- #
# Billing tools
# --------------------------------------------------------------------------- #
@tool(context=True)
def lookup_account(account_number: str, tool_context: ToolContext) -> Dict[str, Any]:
    """Look up a customer account profile by account number.

    Returns name, tariff, status, postcode and whether the account is on a
    payment plan. Only the signed-in customer's own account can be looked up;
    any other account number returns ACCESS_DENIED.

    Args:
        account_number: The AnyCompany account number, e.g. ACC-100123.

    Returns:
        The account profile, or an error payload when access is denied or the
        account is unknown.
    """
    _, denied = require_session(tool_context, "lookup_account")
    if denied:
        return denied
    account_number = (account_number or "").strip()
    if not account_number:
        return {"error": "MISSING_PARAMETER", "message": "account_number is required."}
    account_number, denied = authorize_account(tool_context, account_number, "lookup_account")
    if denied:
        return denied

    account = mock_data.get_account(account_number)
    if account is None:
        logger.info("lookup_account miss (account not found)")
        return _account_not_found(account_number)

    return {
        "account_number": account["account_number"],
        "name": account["name"],
        "tariff": account["tariff"],
        "status": account["status"],
        "postcode": account["postcode"],
        "on_payment_plan": account["on_payment_plan"],
    }


@tool(context=True)
def check_balance(account_number: str, tool_context: ToolContext) -> Dict[str, Any]:
    """Retrieve the current balance and payment status for an account.

    Returns balance_gbp, due_date, last_payment and status. Only the signed-in
    customer's own account can be checked; any other account number returns
    ACCESS_DENIED.

    Args:
        account_number: The AnyCompany account number, e.g. ACC-100123.

    Returns:
        The balance payload, or an error payload when access is denied or the
        account is unknown.
    """
    _, denied = require_session(tool_context, "check_balance")
    if denied:
        return denied
    account_number = (account_number or "").strip()
    if not account_number:
        return {"error": "MISSING_PARAMETER", "message": "account_number is required."}
    account_number, denied = authorize_account(tool_context, account_number, "check_balance")
    if denied:
        return denied

    account = mock_data.get_account(account_number)
    if account is None:
        logger.info("check_balance miss (account not found)")
        return _account_not_found(account_number)

    return {
        "account_number": account["account_number"],
        "balance_gbp": account["balance_gbp"],
        "due_date": account["due_date"],
        "last_payment": account["last_payment"],
        "status": account["status"],
    }


# --------------------------------------------------------------------------- #
# Scheduling tools
# --------------------------------------------------------------------------- #
@tool
def check_availability(
    appointment_type: str, postcode: str, preferred_date: str = ""
) -> Dict[str, Any]:
    """List available appointment slots for an appointment type and postcode,
    optionally near a preferred ISO date.

    Returns a list of slots with slot_id, date, time_window and engineer_type.

    Args:
        appointment_type: One of METER_READING, ENGINEER_VISIT,
            LEAK_INVESTIGATION or EV_CHARGER_INSTALL.
        postcode: The customer's UK postcode, e.g. M14 5TG.
        preferred_date: Optional preferred date in ISO format (YYYY-MM-DD).

    Returns:
        A payload with ``appointment_type``, ``postcode`` and a ``slots`` list,
        or an error payload for invalid input.
    """
    appointment_type = (appointment_type or "").strip()
    postcode = (postcode or "").strip()
    preferred = (preferred_date or "").strip() or None

    if not appointment_type or not postcode:
        return {
            "error": "MISSING_PARAMETER",
            "message": "appointment_type and postcode are both required.",
            "valid_appointment_types": mock_data.VALID_APPOINTMENT_TYPES,
        }

    try:
        slots = mock_data.list_appointment_slots(appointment_type, postcode, preferred)
    except ValueError as error:
        logger.info("check_availability rejected input: %s", error)
        return {
            "error": "INVALID_APPOINTMENT_TYPE",
            "message": str(error),
            "valid_appointment_types": mock_data.VALID_APPOINTMENT_TYPES,
        }

    return {
        "appointment_type": appointment_type.upper(),
        "postcode": postcode.upper(),
        "slots": slots,
    }


@tool(context=True)
def book_appointment(
    account_number: str, slot_id: str, contact_phone: str, tool_context: ToolContext
) -> Dict[str, Any]:
    """Book a previously listed slot for an account.

    Returns the booking_reference, confirmed_date, confirmed_time_window,
    appointment_type and a CONFIRMED status. Bookings can only be made for the
    signed-in customer's own account; any other account number returns
    ACCESS_DENIED.

    Args:
        account_number: The AnyCompany account number the booking is for.
        slot_id: The slot_id returned by check_availability.
        contact_phone: A contact phone number for the engineer to confirm.

    Returns:
        The booking confirmation, or an error payload when access is denied or
        the input is invalid.
    """
    _, denied = require_session(tool_context, "book_appointment")
    if denied:
        return denied
    account_number = (account_number or "").strip()
    slot_id = (slot_id or "").strip()
    contact_phone = (contact_phone or "").strip()

    missing = [
        name
        for name, value in (
            ("account_number", account_number),
            ("slot_id", slot_id),
            ("contact_phone", contact_phone),
        )
        if not value
    ]
    if missing:
        return {
            "error": "MISSING_PARAMETER",
            "message": "account_number, slot_id and contact_phone are all required.",
            "missing": missing,
        }
    account_number, denied = authorize_account(tool_context, account_number, "book_appointment")
    if denied:
        return denied

    # Confirm the account exists before booking (CRM pre-flight check).
    account = mock_data.get_account(account_number)
    if account is None:
        logger.info("book_appointment rejected (account not found)")
        return {
            "error": "ACCOUNT_NOT_FOUND",
            "account_number": account_number,
            "message": (
                f"Cannot book an appointment: account '{account_number}' was not "
                "found. Please confirm the account number."
            ),
        }

    booking = mock_data.create_booking(
        account_number=account_number,
        slot_id=slot_id,
        contact_phone=contact_phone,
    )
    return {
        "booking_reference": booking["booking_reference"],
        "confirmed_date": booking["confirmed_date"],
        "confirmed_time_window": booking["confirmed_time_window"],
        "appointment_type": booking["appointment_type"],
        "status": booking["status"],
    }


@tool(context=True)
def cancel_appointment(booking_reference: str, tool_context: ToolContext) -> Dict[str, Any]:
    """Cancel an existing appointment by its booking reference.

    Returns the booking_reference and a CANCELLED status. Only bookings on the
    signed-in customer's own account can be cancelled; any other reference
    returns BOOKING_NOT_FOUND.

    Args:
        booking_reference: The booking reference to cancel, e.g. APPT-100001.

    Returns:
        The cancellation acknowledgement, or an error payload when access is
        denied, the booking isn't on this account, or input is missing.
    """
    account, denied = require_session(tool_context, "cancel_appointment")
    if denied:
        return denied
    booking_reference = (booking_reference or "").strip()
    if not booking_reference:
        return {
            "error": "MISSING_PARAMETER",
            "message": "booking_reference is required.",
        }
    # The lookup is scoped to the signed-in account, so another customer's
    # booking and an unknown reference give the same answer.
    if mock_data.get_booking(booking_reference, account) is None:
        logger.warning(
            "cancel_appointment refused (call %s): no such booking on the signed-in account "
            "(an unknown reference or another account's)",
            call_id(tool_context),
        )
        return dict(BOOKING_NOT_FOUND)
    return mock_data.cancel_booking(booking_reference)


# --------------------------------------------------------------------------- #
# Escalation tools
# --------------------------------------------------------------------------- #
# The one case raised with nobody signed in: an emergency (no water, a major
# leak, a gas-like smell, danger to life). Safety comes before sign-in, so the
# case is recorded against no account and no account is looked up.
EMERGENCY_CATEGORY = "SUPPLY_ISSUE"
EMERGENCY_PRIORITY = "CRITICAL"


def _open_emergency_ticket(issue_summary: str, tool_context: ToolContext) -> Dict[str, Any]:
    """Open a CRITICAL supply-issue case with no account, for a caller nobody signed in."""
    ticket = mock_data.open_ticket(
        account_number="", issue_summary=issue_summary, category=EMERGENCY_CATEGORY, priority=EMERGENCY_PRIORITY
    )
    logger.warning(
        "create_ticket (call %s): emergency case %s raised with nobody signed in",
        call_id(tool_context),
        ticket["ticket_id"],
    )
    return {
        "ticket_id": ticket["ticket_id"],
        "status": ticket["status"],
        "category": ticket["category"],
        "priority": ticket["priority"],
        "sla_hours": ticket["sla_hours"],
        "created_at": ticket["created_at"],
        "account": None,
        "note": "Raised without an account because nobody is signed in.",
    }


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
@tool(context=True)
def create_ticket(
    issue_summary: str,
    category: str,
    tool_context: ToolContext,
    account_number: str = "",
    priority: str = "MEDIUM",
) -> Dict[str, Any]:
    """Open a case/ticket for an issue that cannot be resolved by automation.

    Returns ticket_id, status OPEN, category, priority, sla_hours and created_at.
    Tickets can only be opened on the signed-in customer's own account; any other
    account number returns ACCESS_DENIED. Leave account_number empty to use the
    signed-in account, so an emergency is never held up by asking for it. One
    exception: with nobody signed in, an emergency (category SUPPLY_ISSUE,
    priority CRITICAL) can still be raised; it is recorded against no account
    and any account_number is ignored.

    Args:
        issue_summary: A concise summary of the customer's issue.
        category: One of BILLING_DISPUTE, SUPPLY_ISSUE, COMPLAINT, VULNERABILITY
            or OTHER.
        account_number: Optional. The account the ticket relates to; leave it
            out or empty to use the signed-in account.
        priority: Optional priority: LOW, MEDIUM (default), HIGH or CRITICAL.

    Returns:
        The ticket payload, or an error payload when access is denied or the
        input is invalid or missing.
    """
    account_number = (account_number or "").strip()
    issue_summary = (issue_summary or "").strip()
    category = (category or "").strip()
    priority = (priority or "").strip() or "MEDIUM"

    if session_account(tool_context) is None:
        if category.upper() == EMERGENCY_CATEGORY and priority.upper() == EMERGENCY_PRIORITY:
            if not issue_summary:
                return {
                    "error": "MISSING_PARAMETER",
                    "message": "issue_summary is required.",
                    "missing": ["issue_summary"],
                }
            return _open_emergency_ticket(issue_summary, tool_context)
        _, denied = require_session(tool_context, "create_ticket")
        return denied

    # Empty means the signed-in account. It comes from the session, not the
    # model, so a caller who can't recall their number still gets a case.
    account_number = account_number or session_account(tool_context)
    missing = [
        name
        for name, value in (
            ("issue_summary", issue_summary),
            ("category", category),
        )
        if not value
    ]
    if missing:
        return {
            "error": "MISSING_PARAMETER",
            "message": "issue_summary and category are both required.",
            "missing": missing,
            "valid_categories": mock_data.VALID_TICKET_CATEGORIES,
            "valid_priorities": mock_data.VALID_PRIORITIES,
        }
    account_number, denied = authorize_account(tool_context, account_number, "create_ticket")
    if denied:
        return denied

    try:
        ticket = mock_data.open_ticket(
            account_number=account_number,
            issue_summary=issue_summary,
            category=category,
            priority=priority,
        )
    except ValueError as error:
        logger.info("create_ticket rejected input: %s", error)
        return {
            "error": "INVALID_PARAMETER",
            "message": str(error),
            "valid_categories": mock_data.VALID_TICKET_CATEGORIES,
            "valid_priorities": mock_data.VALID_PRIORITIES,
        }

    return {
        "ticket_id": ticket["ticket_id"],
        "status": ticket["status"],
        "category": ticket["category"],
        "priority": ticket["priority"],
        "sla_hours": ticket["sla_hours"],
        "created_at": ticket["created_at"],
    }


@tool(context=True)
def transfer_to_agent(
    ticket_id: str, reason: str, tool_context: ToolContext, account_number: str = ""
) -> Dict[str, Any]:
    """Hand the conversation off to a human agent via Amazon Connect (simulated).

    Returns transfer_id, ticket_id, queue, assigned_team, estimated_wait_minutes,
    connect_contact_id and a TRANSFERRED status. Tickets opened on the signed-in
    customer's own account can be transferred. With nobody signed in, only an
    emergency case raised that way can be: it always goes to the emergency team,
    once (asking again returns the first transfer).

    Args:
        ticket_id: The ticket_id created for this issue.
        reason: Why the transfer is needed; used to infer the target queue/team.
        account_number: Optional customer account number for context; it must
            be the signed-in account.

    Returns:
        The transfer payload, or an error payload when access is denied, the
        ticket isn't on this account, or input is missing.
    """
    account = session_account(tool_context)
    ticket_id = (ticket_id or "").strip()
    reason = (reason or "").strip()
    requested_account = (account_number or "").strip()
    missing = [
        name
        for name, value in (("ticket_id", ticket_id), ("reason", reason))
        if not value
    ]
    if missing:
        return {
            "error": "MISSING_PARAMETER",
            "message": "ticket_id and reason are both required.",
            "missing": missing,
        }
    if account is None:
        # Nobody signed in: only an emergency case raised that way (no account)
        # can be handed to a person; any account_number is ignored.
        ticket = mock_data.get_ticket(ticket_id, None)
        if ticket is None:
            _, denied = require_session(tool_context, "transfer_to_agent")
            return denied
        return _transfer(ticket, reason, None, route=mock_data.EMERGENCY_TRANSFER_ROUTE, once=True)

    if requested_account:
        _, denied = authorize_account(tool_context, requested_account, "transfer_to_agent")
        if denied:
            return denied
    # Scoped to the signed-in account, like cancel_appointment's lookup.
    ticket = mock_data.get_ticket(ticket_id, account)
    if ticket is None:
        logger.warning(
            "transfer_to_agent refused (call %s): no such ticket on the signed-in account "
            "(an unknown id or another account's)",
            call_id(tool_context),
        )
        return dict(TICKET_NOT_FOUND)

    return _transfer(ticket, reason, account)


def _transfer(
    ticket: Dict[str, Any],
    reason: str,
    account: Optional[str],
    route: Optional[Dict[str, Any]] = None,
    once: bool = False,
) -> Dict[str, Any]:
    """Hand an authorised ticket to a person and return the transfer payload."""
    transfer = mock_data.simulate_transfer(
        ticket_id=ticket["ticket_id"], reason=reason, account_number=account, route=route, once=once
    )
    return {
        "transfer_id": transfer["transfer_id"],
        "ticket_id": transfer["ticket_id"],
        "queue": transfer["queue"],
        "assigned_team": transfer["assigned_team"],
        "estimated_wait_minutes": transfer["estimated_wait_minutes"],
        "connect_contact_id": transfer["connect_contact_id"],
        "status": transfer["status"],
    }
