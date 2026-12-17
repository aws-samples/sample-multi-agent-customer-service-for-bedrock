"""Share the read-only customer-service tools with any MCP client, over stdio.

The server lists three tools, ``lookup_account``, ``check_balance`` and
``check_availability``, with the same names, descriptions and input schemas the
specialist agents see. Each call runs through the same Strands tool code the
agents use, so the account rule from :mod:`agents.session` applies unchanged:

* The signed-in account is set once, when the server starts
  (``--account ACC-100123``), by whoever launches it. It is never taken from a
  tool's arguments.
* ``lookup_account`` and ``check_balance`` refuse any other account with the
  same ``ACCESS_DENIED`` payload as in the agents, and with no ``--account``
  they refuse all access (``NOT_SIGNED_IN``).
* ``check_availability`` takes a postcode, not an account, so it needs no
  sign-in.

Tools that change data (booking, cancelling, tickets, transfers) aren't served;
see the README "MCP server". The server speaks MCP over stdin/stdout only and
opens no network port. Logs go to stderr, because stdout carries the protocol.

An MCP client starts it from its config with the installed command
``anycompany-mcp-server --account ACC-100123``. Prefer that to
``python -m mcp_server``: ``-m`` puts the client's working directory first on
the import path, so a folder there named ``agents`` or ``mcp_server`` would be
imported instead of this code (``python -I -m mcp_server`` avoids that too).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid
from typing import Any, Dict, List, Optional, Sequence

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from agents import tools
from agents.session import checked_account, parse_account_option, session_state

logger: logging.Logger = logging.getLogger(__name__)

SERVER_NAME = "anycompany-customer-service"
SERVER_VERSION = "1.0.0"

# The only tools served. They read data; none of them changes anything.
SERVED_TOOLS = (tools.lookup_account, tools.check_balance, tools.check_availability)

INSTRUCTIONS = (
    "Read-only customer-service tools for the fictional AnyCompany Energy sample. "
    "lookup_account and check_balance work only for the account this server was "
    "started for; any other account returns ACCESS_DENIED. check_availability "
    "lists appointment slots for a postcode. Nothing here books, cancels or "
    "changes anything."
)

READ_ONLY = types.ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)


def tool_listing() -> List[types.Tool]:
    """Return the served tools, as the specialist agents see them (name, description, schema)."""
    return [
        types.Tool(
            name=tool.tool_name,
            description=tool.tool_spec["description"],
            inputSchema=tool.tool_spec["inputSchema"]["json"],
            annotations=READ_ONLY,
        )
        for tool in SERVED_TOOLS
    ]


async def run_tool(tool: Any, arguments: Optional[Dict[str, Any]], account: Optional[str]) -> Dict[str, Any]:
    """Run one call through the Strands tool, as an agent would, and return its ToolResult.

    The invocation state carries the signed-in account (or none), so the tool's
    own account check decides the outcome. Strands validates the arguments
    against the tool's schema first.
    """
    state: Dict[str, Any] = {"agent": None, **session_state(account)}
    # A fresh id per call, so each refusal log line names its own call.
    tool_use = {"toolUseId": f"mcp-{uuid.uuid4().hex[:12]}", "name": tool.tool_name, "input": arguments or {}}
    result: Optional[Dict[str, Any]] = None
    async for event in tool.stream(tool_use, state):
        if hasattr(event, "tool_result"):
            result = event.tool_result
    if result is None:  # pragma: no cover - Strands always ends with a result
        raise RuntimeError(f"{tool.tool_name} returned no result")
    return result


def build_server(account: Optional[str]) -> Server:
    """Build the MCP server for one signed-in account (``None``: nobody signed in).

    Raises:
        TypeError, ValueError: ``account`` is set but isn't a non-blank string.
    """
    signed_in = checked_account(account)
    by_name = {tool.tool_name: tool for tool in SERVED_TOOLS}

    async def on_list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tool_listing())

    async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        tool = by_name.get(params.name)
        if tool is None:
            served = ", ".join(by_name)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"Unknown tool '{params.name}'. This server shares only: {served}.")],
                isError=True,
            )
        result = await run_tool(tool, params.arguments, signed_in)
        text = "".join(part.get("text", "") for part in result.get("content", []) if isinstance(part, dict))
        # A refusal (ACCESS_DENIED and the like) is a normal result, as in the
        # agents; only a failed call (bad arguments, a crash) is an error.
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            isError=result.get("status") == "error",
        )

    return Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        instructions=INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def serve(account: Optional[str]) -> None:
    """Serve MCP over stdin/stdout until the client disconnects."""
    server = build_server(account)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse the command line and serve."""
    parser = argparse.ArgumentParser(
        prog="anycompany-mcp-server",
        description="Share the read-only customer-service tools over MCP (stdio).",
    )
    parser.add_argument(
        "--account",
        type=parse_account_option,
        help=(
            "The signed-in sample account for this session, e.g. ACC-100123. Without it, "
            "lookup_account and check_balance refuse access; check_availability still works."
        ),
    )
    args = parser.parse_args(argv)
    # stdout carries the MCP protocol, so logs must go to stderr.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    if args.account is None:
        logger.warning("No --account given: account tools will refuse access (NOT_SIGNED_IN).")
    asyncio.run(serve(args.account))
    return 0
