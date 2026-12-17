"""Test helpers: run a tool the way an agent does, and a scripted stand-in model.

Tools run through Strands' own tool path (``tool.stream``), so the
``ToolContext`` a tool sees is built by Strands from the invocation state, as in
an agent run. :class:`ScriptedModel` replaces Bedrock so a whole supervisor ->
specialist -> tool run can be tested without AWS.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Dict, List, Optional

from strands.models import Model

from agents.session import session_state


def signed_in(account: Optional[str]) -> Dict[str, Any]:
    """Invocation state for a conversation signed in as ``account`` (None: nobody)."""
    return session_state(account)


def run_tool(tool: Any, invocation_state: Dict[str, Any], **tool_input: Any) -> Dict[str, Any]:
    """Run a Strands tool as an agent would and return its JSON result.

    Args:
        tool: A Strands ``@tool``.
        invocation_state: The invocation state to run it with. An ``agent`` key
            is added, because Strands needs one to build a ``ToolContext``.
        **tool_input: The tool's input, as the model would send it.
    """
    state = {"agent": None, **invocation_state}
    tool_use = {"toolUseId": "test-1", "name": tool.tool_name, "input": tool_input}

    async def _collect() -> Optional[Dict[str, Any]]:
        result = None
        async for event in tool.stream(tool_use, state):
            if hasattr(event, "tool_result"):
                result = event.tool_result
        return result

    result = asyncio.run(_collect())
    assert result is not None, f"{tool.tool_name} returned no result"
    assert result["status"] == "success", result
    return json.loads(result["content"][0]["text"])


class ScriptedModel(Model):
    """A stand-in model that calls one planned tool, then repeats its result.

    ``plan`` maps tool names to the input to call them with. On a fresh turn the
    model calls the first planned tool the agent offers; once that tool's result
    is in the conversation, it answers with the result text verbatim. Every
    agent in a run can share one plan, because each agent offers different tools.
    """

    def __init__(self, plan: Dict[str, Dict[str, Any]]) -> None:
        self.plan = plan
        self.calls: List[str] = []

    def update_config(self, **model_config: Any) -> None:  # pragma: no cover - unused
        pass

    def get_config(self) -> Dict[str, Any]:  # pragma: no cover - unused
        return {}

    async def structured_output(self, *args: Any, **kwargs: Any):  # pragma: no cover - unused
        raise NotImplementedError
        yield  # makes this an async generator, as the interface expects

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs: Any) -> AsyncIterator[dict]:
        last = messages[-1]["content"] if messages else []
        results = [block["toolResult"] for block in last if "toolResult" in block]
        yield {"messageStart": {"role": "assistant"}}
        if results:
            text = "".join(part.get("text", "") for part in results[-1]["content"])
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        offered = [spec["name"] for spec in tool_specs or []]
        name = next(name for name in self.plan if name in offered)
        self.calls.append(name)
        yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"call-{len(self.calls)}", "name": name}}}}
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(self.plan[name])}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def force_collisions(monkeypatch, draws: int = 2, digits: str = "000001") -> None:
    """Make the first ``draws`` id hashes return the same digits, forcing a collision."""
    from agents import mock_data

    real = mock_data._stable_digits
    seen: List[str] = []

    def colliding(seed: str, length: int) -> str:
        seen.append(seed)
        return digits if len(seen) <= draws else real(seed, length)

    monkeypatch.setattr(mock_data, "_stable_digits", colliding)
