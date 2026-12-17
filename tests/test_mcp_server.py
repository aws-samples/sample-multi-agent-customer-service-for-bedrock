"""The MCP server shares only the read-only tools, with the same account rule.

Most tests connect an MCP client to the server in process, or call the
command-line entry point in process. Two have the MCP client start the installed
``anycompany-mcp-server`` command and talk to it over stdio, as a real client
would (one of them from a folder holding a planted ``agents`` package). No AWS
calls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

# strands-agents also accepts mcp 1.x, which has no Client; skip only for that,
# so a real import failure under mcp 2.x still fails the run.
if int(version("mcp").split(".")[0]) < 2:  # pragma: no cover - depends on the installed mcp
    pytest.skip(f"needs mcp>=2.1 (found {version('mcp')}): pip install -e '.[test]'", allow_module_level=True)

from mcp import Client, StdioServerParameters  # noqa: E402

from agents import tools  # noqa: E402
from agents.session import ACCOUNT_MISMATCH, NOT_SIGNED_IN  # noqa: E402
from mcp_server import server as server_module  # noqa: E402
from mcp_server.server import SERVED_TOOLS, build_server, main  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
COMMAND = Path(sys.executable).parent / "anycompany-mcp-server"  # installed by pip install -e .
# Without the installed command, start it the other way that ignores the working
# directory, so the stdio and shadowing tests still run instead of skipping.
LAUNCH = [str(COMMAND)] if COMMAND.exists() else [sys.executable, "-I", "-m", "mcp_server"]
ACCOUNTS = ["ACC-100123", "ACC-100456", "ACC-100789"]
WRITE_TOOLS = ["book_appointment", "cancel_appointment", "create_ticket", "transfer_to_agent", "classify_intent"]


def call(server_or_params, name, arguments):
    """Call one tool and return (is_error, text)."""
    async def _call():
        async with Client(server_or_params) as client:
            result = await client.call_tool(name, arguments)
            return result.is_error, result.content[0].text
    return asyncio.run(_call())


def listing(server_or_params):
    async def _list():
        async with Client(server_or_params) as client:
            return (await client.list_tools()).tools
    return asyncio.run(_list())


def test_lists_only_the_read_only_tools_with_the_agents_schemas():
    listed = {tool.name: tool for tool in listing(build_server("ACC-100123"))}
    assert sorted(listed) == ["check_availability", "check_balance", "lookup_account"]
    for tool in SERVED_TOOLS:
        assert listed[tool.tool_name].description == tool.tool_spec["description"]
        assert listed[tool.tool_name].input_schema == tool.tool_spec["inputSchema"]["json"]
        assert listed[tool.tool_name].annotations.read_only_hint is True
        assert listed[tool.tool_name].annotations.destructive_hint is False


@pytest.mark.parametrize("name", WRITE_TOOLS)
def test_tools_that_change_data_are_not_served(name):
    is_error, text = call(build_server("ACC-100123"), name, {})
    assert is_error and text.startswith(f"Unknown tool '{name}'")


@pytest.mark.parametrize("account", ACCOUNTS)
@pytest.mark.parametrize("tool", ["lookup_account", "check_balance"])
def test_own_account_works(account, tool):
    is_error, text = call(build_server(account), tool, {"account_number": account.lower()})
    assert not is_error
    assert json.loads(text)["account_number"] == account


@pytest.mark.parametrize("account", ACCOUNTS)
@pytest.mark.parametrize("tool", ["lookup_account", "check_balance"])
@pytest.mark.parametrize("other", ["real", "unknown"])
def test_another_account_is_denied_the_same_way(account, tool, other):
    requested = next(a for a in ACCOUNTS if a != account) if other == "real" else "ACC-999999"
    is_error, text = call(build_server(account), tool, {"account_number": requested})
    assert not is_error  # a refusal is a normal result, as in the agents
    assert json.loads(text) == ACCOUNT_MISMATCH


@pytest.mark.parametrize("tool", ["lookup_account", "check_balance"])
def test_no_account_fails_closed(tool):
    is_error, text = call(build_server(None), tool, {"account_number": "ACC-100123"})
    assert json.loads(text) == NOT_SIGNED_IN


@pytest.mark.parametrize("account,error", [("", ValueError), ("   ", ValueError), (100123, TypeError)])
def test_an_unusable_account_is_rejected_not_treated_as_nobody(account, error):
    with pytest.raises(error):
        build_server(account)


@pytest.mark.parametrize("bad", ["acc-12", "ACC-1001234", "100123", ""])
def test_the_command_rejects_a_malformed_account(bad, monkeypatch, capsys):
    monkeypatch.setattr(server_module, "serve", lambda account: pytest.fail("served with a malformed account"))
    with pytest.raises(SystemExit) as stopped:
        main(["--account", bad])
    assert stopped.value.code == 2 and "expected an account number like ACC-100123" in capsys.readouterr().err


def test_the_account_comes_from_the_server_not_the_arguments():
    # Extra arguments that try to set the signed-in account are ignored.
    forged = {"authenticated_account": "ACC-100456",
              "tool_context": {"invocation_state": {"authenticated_account": "ACC-100456"}}}
    _, text = call(build_server(None), "check_balance", {"account_number": "ACC-100456", **forged})
    assert json.loads(text) == NOT_SIGNED_IN
    _, text = call(build_server("ACC-100123"), "check_balance", {"account_number": "ACC-100456", **forged})
    assert json.loads(text) == ACCOUNT_MISMATCH


def test_check_availability_needs_no_sign_in():
    is_error, text = call(build_server(None), "check_availability",
                          {"appointment_type": "METER_READING", "postcode": "M14 5TG", "preferred_date": "2026-06-25"})
    assert not is_error and len(json.loads(text)["slots"]) == 6


def test_results_match_the_agents_tools():
    # Same payload as the in-agent tool, for the same call.
    from helpers import run_tool, signed_in

    expected = run_tool(tools.check_balance, signed_in("ACC-100456"), account_number="ACC-100456")
    _, text = call(build_server("ACC-100456"), "check_balance", {"account_number": "ACC-100456"})
    assert json.loads(text) == expected


def test_bad_arguments_are_an_error():
    is_error, text = call(build_server("ACC-100123"), "check_balance", {})
    assert is_error and "account_number" in text


def test_over_stdio_with_the_installed_command():
    params = StdioServerParameters(command=LAUNCH[0], args=[*LAUNCH[1:], "--account", "ACC-100123"], cwd=str(REPO))
    assert sorted(tool.name for tool in listing(params)) == ["check_availability", "check_balance", "lookup_account"]
    is_error, text = call(params, "check_balance", {"account_number": "ACC-100456"})
    assert not is_error and json.loads(text) == ACCOUNT_MISMATCH
    is_error, text = call(params, "check_balance", {"account_number": "ACC-100123"})
    assert json.loads(text)["balance_gbp"] == 142.50


def test_a_folder_named_agents_where_the_client_starts_it_isnt_imported(tmp_path):
    # MCP clients start stdio servers in their own working directory. A package
    # there with the same name must not replace this repo's code.
    planted = tmp_path / "agents"
    planted.mkdir()
    (planted / "__init__.py").write_text("raise SystemExit('the planted agents package was imported')\n")
    params = StdioServerParameters(command=LAUNCH[0], args=[*LAUNCH[1:], "--account", "ACC-100123"], cwd=str(tmp_path))
    is_error, text = call(params, "check_balance", {"account_number": "ACC-100456"})
    assert json.loads(text) == ACCOUNT_MISMATCH


def _fake_serve(monkeypatch):
    """Stand in for serving over stdio; return (accounts served, logging set-ups)."""
    served, configured = [], []

    async def fake_serve(account):
        served.append(account)

    monkeypatch.setattr(server_module, "serve", fake_serve)
    monkeypatch.setattr(server_module.logging, "basicConfig", lambda **kwargs: configured.append(kwargs))
    return served, configured


def test_no_account_warns_on_startup_and_logs_to_stderr(monkeypatch, caplog):
    served, configured = _fake_serve(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="mcp_server.server"):
        assert main([]) == 0
    assert served == [None] and "No --account given" in caplog.text
    # stdout carries the MCP protocol, so logs must go to stderr.
    assert [c["stream"] for c in configured] == [sys.stderr]


def test_the_command_serves_the_given_account_in_its_one_form(monkeypatch, caplog):
    served, _ = _fake_serve(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="mcp_server.server"):
        assert main(["--account", "acc 100456"]) == 0
    assert served == ["ACC-100456"] and "No --account given" not in caplog.text


def test_each_call_gets_its_own_id_in_the_logs(caplog):
    server = build_server(None)
    with caplog.at_level(logging.WARNING, logger="agents.session"):
        call(server, "check_balance", {"account_number": "ACC-100123"})
        call(server, "check_balance", {"account_number": "ACC-100123"})
    ids = re.findall(r"call (mcp-[0-9a-f]{12})\)", caplog.text)
    assert len(ids) == 2 and ids[0] != ids[1]
