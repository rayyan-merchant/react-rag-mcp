"""
The ACTION layer: the application (not the LLM) executes tool calls here, over MCP.

Every outcome - success or any kind of failure - becomes an `Observation` with
readable text. Failures are deliberately returned to the LLM as observations
instead of raising, so the model can read the error and correct itself on the
next iteration (that is what makes the loop robust).

Failure kinds handled:
    unknown_tool    the model asked for a tool the server does not expose
    bad_arguments   arguments are not an object, miss required fields, or have wrong types
    tool_error      the server ran the tool and reported isError, or the call raised / timed out
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

from agent.llm import ToolCall

MAX_OBSERVATION_CHARS = 4000     # bound context growth: long tool output is cut and says so
CALL_TIMEOUT_SECONDS = 60


@dataclass
class Observation:
    kind: str          # "ok" | "unknown_tool" | "bad_arguments" | "tool_error" | "duplicate"
    text: str          # what is handed back to the LLM

    @property
    def ok(self) -> bool:
        return self.kind == "ok"


def _coerce(arguments: dict, schema: dict) -> dict:
    """Small models often send numbers as strings ("3"). Fix only that harmless case."""
    fixed = dict(arguments)
    for key, spec in schema.get("properties", {}).items():
        value = fixed.get(key)
        if isinstance(value, str) and spec.get("type") in ("integer", "number"):
            try:
                fixed[key] = int(value) if spec["type"] == "integer" else float(value)
            except ValueError:
                pass
    return fixed


class MCPToolbox:
    def __init__(self, session):
        self.session = session            # an initialised mcp.ClientSession
        self.tools: dict[str, Any] = {}

    async def load(self) -> None:
        """MCP tools/list: discover what the server offers."""
        self.tools = {t.name: t for t in (await self.session.list_tools()).tools}

    def llm_schemas(self) -> list[dict]:
        """Repack MCP tool definitions in the function-calling format the LLM expects."""
        return [{"type": "function",
                 "function": {"name": t.name, "description": t.description or "",
                              "parameters": t.input_schema}}
                for t in self.tools.values()]

    async def execute(self, call: ToolCall) -> Observation:
        # 1. invalid tool name
        tool = self.tools.get(call.name)
        if tool is None:
            return Observation("unknown_tool",
                               f"ERROR: there is no tool named '{call.name}'. "
                               f"Available tools: {', '.join(self.tools)}. Choose one of these.")

        # 2. malformed arguments (JSON text, wrong shape, missing/ill-typed fields)
        arguments = call.arguments
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError as exc:
                return Observation("bad_arguments",
                                   f"ERROR: arguments for '{call.name}' are not valid JSON ({exc}). "
                                   "Send a JSON object.")
        if not isinstance(arguments, dict):
            return Observation("bad_arguments",
                               f"ERROR: arguments for '{call.name}' must be an object, "
                               f"got {type(arguments).__name__}.")
        arguments = _coerce(arguments, tool.input_schema)
        errors = sorted(Draft202012Validator(tool.input_schema).iter_errors(arguments),
                        key=lambda e: list(e.path))
        if errors:
            problems = "; ".join(
                (f"'{'.'.join(map(str, e.path))}': {e.message}" if e.path else e.message) for e in errors)
            return Observation("bad_arguments",
                               f"ERROR: invalid arguments for '{call.name}': {problems}. "
                               f"Expected schema: {json.dumps(tool.input_schema.get('properties', {}))}; "
                               f"required: {tool.input_schema.get('required', [])}.")

        # 3. the real MCP call, protected against server errors and hangs
        try:
            result = await asyncio.wait_for(self.session.call_tool(call.name, arguments),
                                            timeout=CALL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            return Observation("tool_error", f"ERROR: '{call.name}' timed out after {CALL_TIMEOUT_SECONDS}s.")
        except Exception as exc:  # transport failure, protocol error, server crash ...
            return Observation("tool_error", f"ERROR: calling '{call.name}' failed: {type(exc).__name__}: {exc}")

        text = "\n".join(getattr(block, "text", "") for block in result.content).strip() or "(empty result)"
        if result.is_error:
            return Observation("tool_error", f"ERROR from tool '{call.name}': {text[:600]}")
        if text.startswith("Unknown category "):
            return Observation("bad_arguments", f"ERROR from tool '{call.name}': {text}")
        if call.name == "get_document" and text.startswith("There is no document named "):
            return Observation("tool_error", text)
        if len(text) > MAX_OBSERVATION_CHARS:
            text = text[:MAX_OBSERVATION_CHARS] + f"\n... [output cut: {len(text)} chars total]"
        return Observation("ok", text)
