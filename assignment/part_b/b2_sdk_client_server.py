"""
Part B (points 8, 9): the MCP SDK implementation - who is the server, who is the client,
which tools are exposed.

  SERVER : src/server/main.py   -> MCPServer("rag-search-server"), tools registered with @mcp.tool()
  CLIENT : this script          -> ClientSession over stdio_client (the SDK spawns the server)
  TOOLS  : search, search_sections, list_documents, get_document

Run:
    uv run python assignment/part_b/b2_sdk_client_server.py
"""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]
SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.main"],
                               env=dict(os.environ), cwd=str(ROOT))


async def main() -> None:
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            info = await session.initialize()
            print("SERVER  :", info.server_info.name, "| protocol", info.protocol_version)
            print("CLIENT  : ClientSession (this script) speaking JSON-RPC over the server's stdin/stdout")

            tools = (await session.list_tools()).tools
            print(f"\nTOOLS EXPOSED BY THE SERVER ({len(tools)}):")
            for t in tools:
                props = t.input_schema.get("properties", {})
                args = ", ".join(f"{k}:{v.get('type')}" for k, v in props.items()) or "(none)"
                summary = (t.description or "").strip().splitlines()[0]
                print(f"  - {t.name}({args})\n      {summary}")

            print("\nONE CALL THROUGH THE SDK:")
            args = {"query": "dogs on the terrace", "top_k": 2}
            print("  client.call_tool('search_sections',", args, ")")
            result = await session.call_tool("search_sections", args)
            print("  is_error :", result.is_error)
            print("  content  :", [c.type for c in result.content])
            print("  text (first 300 chars):")
            print("   ", result.content[0].text[:300].replace("\n", "\n    "))


if __name__ == "__main__":
    asyncio.run(main())
