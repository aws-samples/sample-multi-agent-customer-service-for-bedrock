"""The signed-in customer for a conversation, and the check the account tools run.

The account a conversation may use is set once, by the app or entrypoint that
signed the customer in (see :func:`agents.supervisor.build_supervisor`), and never
from anything the model writes. It reaches the tools through Strands'
*invocation state*: a dict passed with each agent call that the tools read from
their ``ToolContext`` and that is never sent to the model. The supervisor passes
it on to each specialist it calls, because a nested agent doesn't inherit it.

Every tool that reads or acts on an account compares the account it was asked
for with the signed-in one and refuses any other. The refusal is the same fixed
payload whether or not the other account exists, so it reveals nothing about it.
With no signed-in account the tools fail closed (the one exception, an
emergency case raised against no account, is in :mod:`agents.tools`).

This module has no Strands imports, so it can be used (and tested) on its own.
"""

from __future__ import annotations

import argparse
import logging
import re
from typing import Any, Dict, Optional, Tuple

logger: logging.Logger = logging.getLogger(__name__)

# The invocation-state field that carries the signed-in account number.
SESSION_ACCOUNT_FIELD = "authenticated_account"

# The sample's account-number format (ACC-NNNNNN), checked where an account is
# typed in by hand (the command-line --account options).
ACCOUNT_NUMBER_PATTERN = re.compile(r"ACC-[0-9]{6}")

ACCESS_DENIED = "ACCESS_DENIED"

# Fixed refusal payloads. Neither names an account, so a refusal reads the same
# whatever account the model asked for.
NOT_SIGNED_IN: Dict[str, str] = {
    "error": ACCESS_DENIED,
    "reason": "NOT_SIGNED_IN",
    "message": (
        "No customer is signed in for this conversation, so no account can be "
        "accessed. Ask the customer to sign in."
    ),
}
ACCOUNT_MISMATCH: Dict[str, str] = {
    "error": ACCESS_DENIED,
    "reason": "ACCOUNT_MISMATCH",
    "message": (
        "This conversation can only access the signed-in customer's own account. "
        "Nothing about any other account can be shared or changed."
    ),
}


# An account number written another way: "acc100123", "ACC 100123", "ACC_100123".
# This sample's ids are only ever ACC-NNNNNN, so folding these together is safe
# here. On a backend where those forms are different accounts, drop this.
_LOOSE_ACCOUNT_NUMBER = re.compile(r"ACC[\s_-]*([0-9]{6})")


def normalize_account(value: Any) -> str:
    """Return an account number in its stored form (``ACC-NNNNNN``), or ``""``.

    Trims and upper-cases the value, and writes the sample's account numbers in
    their one stored form, so the signed-in customer's own number still matches
    when it's typed without the hyphen or with a space. Anything that isn't a
    string normalises to ``""``, which never matches.
    """
    if not isinstance(value, str):
        return ""
    text = value.strip().upper()
    loose = _LOOSE_ACCOUNT_NUMBER.fullmatch(text)
    return f"ACC-{loose.group(1)}" if loose else text


def session_state(account: Optional[str]) -> Dict[str, Any]:
    """Return a new invocation-state dict carrying the signed-in account.

    Build a fresh dict for every agent call: Strands adds its own keys to the
    dict it is given.

    Args:
        account: The signed-in account number, or ``None`` when nobody is
            signed in (the tools then fail closed).
    """
    normalized = normalize_account(account)
    return {SESSION_ACCOUNT_FIELD: normalized} if normalized else {}


def checked_account(account: Any) -> Optional[str]:
    """Return a signed-in account in its stored form, or ``None`` for nobody signed in.

    For apps and entrypoints that set the account. ``None`` means nobody is
    signed in; anything else must be a non-blank string, so a value that was
    meant to sign someone in can't quietly become "nobody".

    Raises:
        TypeError: The account isn't a string (for example a number from a database).
        ValueError: The account is a blank string.
    """
    if account is None:
        return None
    if not isinstance(account, str):
        raise TypeError(f"the signed-in account must be a string or None, not {type(account).__name__}")
    normalized = normalize_account(account)
    if not normalized:
        raise ValueError("the signed-in account is blank; pass None for nobody signed in")
    return normalized


def parse_account_option(value: str) -> str:
    """argparse type for ``--account``: a sample account number such as ACC-100123."""
    normalized = normalize_account(value)
    if not ACCOUNT_NUMBER_PATTERN.fullmatch(normalized):
        raise argparse.ArgumentTypeError(f"expected an account number like ACC-100123, got {value!r}")
    return normalized


def call_id(tool_context: Any) -> str:
    """The tool call's id, to tie a log line to one call (it carries no account data)."""
    tool_use = getattr(tool_context, "tool_use", None)
    return str(tool_use.get("toolUseId", "?")) if isinstance(tool_use, dict) else "?"


def session_account(tool_context: Any) -> Optional[str]:
    """Return the signed-in account from a tool's context, or ``None``."""
    state = getattr(tool_context, "invocation_state", None)
    if not isinstance(state, dict):
        return None
    return normalize_account(state.get(SESSION_ACCOUNT_FIELD)) or None


def _why_not_signed_in(tool_context: Any) -> str:
    """Say why no signed-in account was found, without logging any account value."""
    state = getattr(tool_context, "invocation_state", None)
    if not isinstance(state, dict):
        return "the call carried no invocation state"
    if SESSION_ACCOUNT_FIELD not in state or state[SESSION_ACCOUNT_FIELD] is None:
        return "nobody is signed in for this conversation"
    return f"the signed-in account is a blank or non-string value ({type(state[SESSION_ACCOUNT_FIELD]).__name__})"


def require_session(tool_context: Any, tool_name: str) -> Tuple[Optional[str], Optional[Dict[str, str]]]:
    """Return ``(signed-in account, None)``, or ``(None, NOT_SIGNED_IN)`` to fail closed."""
    account = session_account(tool_context)
    if account is None:
        logger.warning("%s refused (call %s): %s", tool_name, call_id(tool_context), _why_not_signed_in(tool_context))
        return None, dict(NOT_SIGNED_IN)
    return account, None


def authorize_account(
    tool_context: Any, requested: Any, tool_name: str
) -> Tuple[Optional[str], Optional[Dict[str, str]]]:
    """Check a model-supplied account number against the signed-in account.

    Call this before any lookup, so a refusal can't depend on whether the
    requested account exists. Use the returned account, not the requested
    value, for the lookup or action.

    Args:
        tool_context: The tool's Strands ``ToolContext``.
        requested: The account number the model passed to the tool.
        tool_name: The calling tool, for the log line (no account ids are logged).

    Returns:
        ``(signed-in account, None)`` when they match, else ``(None, payload)``
        with :data:`NOT_SIGNED_IN` or :data:`ACCOUNT_MISMATCH`.
    """
    account, denied = require_session(tool_context, tool_name)
    if denied is not None:
        return None, denied
    if normalize_account(requested) != account:
        logger.warning(
            "%s refused (call %s): account doesn't match the signed-in account", tool_name, call_id(tool_context)
        )
        return None, dict(ACCOUNT_MISMATCH)
    return account, None
