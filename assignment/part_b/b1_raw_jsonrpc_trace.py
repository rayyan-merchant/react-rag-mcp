"""
Part B (points 6, 7, 10): raw JSON-RPC over stdio, with a recorded trace.

Same wire protocol as steps/02_mcp_raw.py, but this script
  * labels each message with the role it plays in the MCP lifecycle,
  * traces ONE tools/call (client -> server -> client) for the report,
  * also shows what the wire looks like for an unknown tool and for bad arguments,
  * writes a sanitized copy (long text cut, ids kept) to evidence/b1_trace.json.

Run (from the project root):
    uv run python assignment/part_b/b1_raw_jsonrpc_trace.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evidence" / "b1_trace.json"
PROTOCOL_VERSION = "2025-06-18"   # same value the starter's step 2 announces
CUT = 2000                        # retain full protocol/error evidence, cap long strings

trace: list[dict] = []


def sanitize(obj):
    """Cut long strings so the trace fits in a report. Structure and ids are untouched."""
    if isinstance(obj, str) and len(obj) > CUT:
        return f"{obj[:CUT]}... [{len(obj) - CUT} more chars cut]"
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def send(proc, message: dict, role: str) -> None:
    print(f"\n--> CLIENT -> SERVER   ({role})")
    print(json.dumps(sanitize(message), indent=2, ensure_ascii=False))
    trace.append({"direction": "client->server", "role": role, "message": sanitize(message)})
    proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")   # newline ends a message
    proc.stdin.flush()


def receive(proc, role: str) -> dict:
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("server exited without answering")
    message = json.loads(line)
    print(f"\n<-- SERVER -> CLIENT   ({role})")
    print(json.dumps(sanitize(message), indent=2, ensure_ascii=False))
    trace.append({"direction": "server->client", "role": role, "message": sanitize(message)})
    return message


def main() -> None:
    print("Starting the MCP server as a child process (stdio transport)...")
    proc = subprocess.Popen(
        [sys.executable, "-m", "server.main"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", env=dict(os.environ), cwd=ROOT,
    )
    try:
        # ---- 1. initialization exchange -------------------------------------------------
        print("\n" + "=" * 70 + "\nPHASE 1: INITIALIZATION  (initialize + notifications/initialized)\n" + "=" * 70)
        send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                               "clientInfo": {"name": "raw-trace-client", "version": "0.1.0"}}},
             "initialize request: client announces protocol version + capabilities")
        init = receive(proc, "initialize response: server announces its version, name, capabilities")
        send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"},
             "notification (no id, no reply): client says it is ready")

        # ---- 2. discovery ---------------------------------------------------------------
        print("\n" + "=" * 70 + "\nPHASE 2: DISCOVERY  (tools/list)\n" + "=" * 70)
        send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
             "tools/list request: 'what can you do?'")
        listing = receive(proc, "tools/list response: names, descriptions, JSON-Schema inputs")
        tools = listing["result"]["tools"]
        print("\nTools exposed:", [t["name"] for t in tools])

        # ---- 3. one tool call, traced end to end ----------------------------------------
        print("\n" + "=" * 70 + "\nPHASE 3: INVOCATION  (tools/call)\n" + "=" * 70)
        send(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "search_sections",
                               "arguments": {"query": "can I bring my dog onto the terrace", "top_k": 1}}},
             "tools/call request: 'run search_sections with these arguments'")
        receive(proc, "tools/call response: result.content[] holds the tool's text output")

        # ---- 4. what failure looks like on the wire -------------------------------------
        print("\n" + "=" * 70 + "\nPHASE 4: FAILURE MODES (used by the Part D agent)\n" + "=" * 70)
        send(proc, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {"name": "book_table", "arguments": {}}},
             "tools/call with a tool name that does not exist")
        receive(proc, "response to unknown tool")
        send(proc, {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                    "params": {"name": "search_sections", "arguments": {"top_k": "many"}}},
             "tools/call with malformed arguments (missing 'query', top_k not an int)")
        receive(proc, "response to bad arguments")
    finally:
        proc.stdin.close()      # EOF on stdin -> server exits
        proc.wait(timeout=20)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSanitized trace saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
