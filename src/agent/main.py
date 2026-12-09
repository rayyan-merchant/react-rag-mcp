"""
Run the ReAct agent against the MCP server.

    uv run python -m agent.main                      # the assignment's challenge request
    uv run python -m agent.main "Is the soup vegan?" # any other question
    uv run python -m agent.main --model qwen3:4b --max-steps 10 --trace evidence/d_trace.json

The server is started as a child process over stdio, exactly like the starter's client.
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.openai_llm import make_llm
from agent.llm import OllamaLLM
from agent.mcp_tools import MCPToolbox
from agent.react_agent import MAX_STEPS_DEFAULT, run_react, trace_table
from server.chunker import chunk_directory
from server.config import CONFIG

CHALLENGE = ("I'm planning to visit the café with my cat. Can I sit outside, what food options are "
             "available, and are there any allergy considerations I should know about?")


async def run(question: str, model: str | None, max_steps: int, think: bool | None, trace_path: str | None,
              decision_mode: str = "native"):
    started = time.perf_counter()
    server = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))
    llm = make_llm(model=model, think=think, num_predict=1050 if decision_mode == "planning" else 512)
    catalog_map: dict[str, dict] = {}
    for chunk in chunk_directory(CONFIG["documents_path"]):
        filename = chunk.metadata["source"]
        entry = catalog_map.setdefault(filename, {"filename": filename, "categories": [], "sections": []})
        if chunk.metadata["category"] not in entry["categories"]:
            entry["categories"].append(chunk.metadata["category"])
        if chunk.metadata["section"] not in entry["sections"]:
            entry["sections"].append(chunk.metadata["section"])
    catalog = [catalog_map[name] for name in sorted(catalog_map)]
    async with stdio_client(server, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            toolbox = MCPToolbox(session)
            await toolbox.load()
            result = await run_react(question, llm, toolbox, max_steps=max_steps,
                                     decision_mode=decision_mode, document_catalog=catalog)
    elapsed_seconds = time.perf_counter() - started

    print("\n" + "=" * 72 + "\nFINAL ANSWER\n" + "=" * 72)
    print(result.answer)
    for w in result.warnings:
        print(f"\n[warning] {w}")
    print("\n" + "=" * 72 + "\nTRACE SUMMARY\n" + "=" * 72)
    print(f"Decision mechanism: {decision_mode}")
    print(f"Elapsed: {elapsed_seconds:.2f}s")
    for index, metrics in enumerate(result.llm_metrics, 1):
        prompt_tps = (metrics.get("prompt_eval_count", 0) / (metrics.get("prompt_eval_duration", 0) / 1e9)
                      if metrics.get("prompt_eval_duration") else None)
        generation_tps = (metrics.get("eval_count", 0) / (metrics.get("eval_duration", 0) / 1e9)
                          if metrics.get("eval_duration") else None)
        print(f"LLM metrics {index}: {json.dumps(metrics)} prompt_tps={prompt_tps} generation_tps={generation_tps}")
    print(trace_table(result))

    if trace_path:
        Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
        Path(trace_path).write_text(json.dumps({
            "time": datetime.now(timezone.utc).isoformat(), "model": llm.model,
            "decision_mode": decision_mode, "question": question,
            "elapsed_seconds": elapsed_seconds, "document_catalog": catalog,
            "stop_reason": result.stop_reason, "iterations": result.iterations,
            "evidence": result.evidence, "warnings": result.warnings, "answer": result.answer,
            "information_needs": result.information_needs, "llm_metrics": result.llm_metrics,
            "decisions": result.decisions,
            "steps": [vars(s) for s in result.steps]}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\ntrace saved to {trace_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", default=CHALLENGE)
    ap.add_argument("--model", default=None, help="Ollama model (default: $OLLAMA_MODEL or qwen3:4b)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS_DEFAULT)
    ap.add_argument("--decision-mode", choices=("native", "json-schema", "planning"), default="planning",
                    help="native tool calls, JSON Schema actions, or planned evidence-backed actions")
    thinking = ap.add_mutually_exclusive_group()
    thinking.add_argument("--think", action="store_true", dest="think", help="enable model thinking")
    thinking.add_argument("--no-think", action="store_false", dest="think", help="disable thinking where supported")
    ap.set_defaults(think=False)
    ap.add_argument("--trace", default=None, help="write the full trace as JSON to this path")
    args = ap.parse_args()
    asyncio.run(run(args.question, args.model, args.max_steps, args.think, args.trace, args.decision_mode))


if __name__ == "__main__":
    main()
