"""
Part C (points 12-15): LLM + RAG, one stage at a time.

For every question the script prints the sequence required by point 14:

    [1] user question
    [2] LLM tool decision        (LLM #1: question + tool definitions -> "call search_sections(...)")
    [3] MCP tool invocation      (the application calls the tool; the LLM never executes anything)
    [4] retrieved context        (the passages that came back)
    [5] LLM response             (LLM #2: question + passages -> answer)

Five questions cover different topics (hours, prices, dietary, directions, facilities). Two more
are NOT answerable from the documents (point 15) so you can see whether the assistant admits it.

    uv run python assignment/part_c/c1_rag_llm_demo.py                  # starter-style prompt
    uv run python assignment/part_c/c1_rag_llm_demo.py --prompt strict  # + safeguard (see below)
    uv run python assignment/part_c/c1_rag_llm_demo.py --prompt strict --max-distance 0.20

Safeguards against fabricated answers (use them if the basic prompt invents something):
    1. PROMPT level      --prompt strict : the model must answer exactly NOT_IN_DOCUMENTS when the
                         passages do not contain the answer, and cite the source file otherwise.
    2. APPLICATION level the app maps NOT_IN_DOCUMENTS to a fixed, honest message (the user never
                         sees a guess), and
                         --max-distance X : the MCP tool itself reports "no sufficiently relevant
                         passages" when the best hit is farther than X (calibrate X with
                         calibrate_threshold.py).
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.openai_llm import make_llm
from agent.llm import OllamaLLM, ToolCall
from agent.mcp_tools import MCPToolbox

ANSWERABLE = [
    "Is the cafe open on Wednesday, and what time does it open on Sunday?",     # hours
    "How much is a cafe latte and an almond croissant?",                         # prices
    "Is there anything on the menu without dairy?",                              # dietary
    "How do I get to the cafe from Kitasawa station?",                           # directions
    "Is there wifi, and can I charge my laptop?",                                # facilities
]
NOT_IN_DOCUMENTS = [
    "Do you serve alcohol or cocktails?",
    "Do you sell gift cards?",
]

BASIC_PROMPT = ("Answer the question using only the reference material below.\n\n"
                "[Reference]\n{context}\n\n[Question]\n{question}\n\n[Answer]")

STRICT_PROMPT = """You answer questions for The Wandering Kettle cafe using ONLY the reference passages below.

Rules:
1. Answer every clause in the question. For a yes/no question, include concrete supporting details
   from the passages; do not return only "yes" or "no" when the passages provide more information.
2. Return a concise answer plus concrete supporting facts in details; address every clause.
3. If the passages do not contain the answer, set answer to exactly NOT_IN_DOCUMENTS, details to [],
   citations to [], and not_in_documents to true.
4. Otherwise cite only source files actually present in the passages and set not_in_documents to false.
5. Never use outside knowledge, never guess, never assume a policy that is not written in the passages.

[Reference]
{context}

[Question]
{question}

[Answer]"""

UNAVAILABLE_MESSAGE = "I couldn't find that in the cafe's documents, so I can't say. Please ask the cafe staff."
INCOMPLETE_MESSAGE = "I found related passages but could not produce a complete cited answer. Please review the retrieved text or ask cafe staff."
STRICT_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Concise complete answer to every clause, including relevant concrete facts from the retrieved text."},
        "details": {"type": "array", "items": {"type": "string"}, "description": "Concrete facts from the retrieved passages that support the answer and address every clause."},
        "citations": {"type": "array", "items": {"type": "string"}},
        "not_in_documents": {"type": "boolean"},
    },
    "required": ["answer", "details", "citations", "not_in_documents"],
    "additionalProperties": False,
}


async def ask(question: str, session, toolbox: MCPToolbox, decide_llm: OllamaLLM, answer_llm: OllamaLLM,
              prompt_template: str, strict: bool) -> None:
    print("\n" + "=" * 76)
    print(f"[1] USER QUESTION      : {question}")

    # [2] LLM tool decision: question + tool definitions in, tool request (or plain text) out
    decision_messages = [{"role": "user", "content": question}]
    tool_schemas = toolbox.llm_schemas()
    if strict:
        decision_messages.insert(0, {"role": "system", "content":
            "For every question asking for facts about The Wandering Kettle, use the available tools "
            "to retrieve evidence before answering, even if you are unsure the documents contain it. "
            "Prefer search_sections for specific facts. Do not answer from prior knowledge. "
            "Search all sections; do not apply an optional category filter."})
        # The optional category filter caused a demonstrated recall failure
        # (dairy question narrowed to menu and excluded dietary evidence). Keep
        # native tool selection, but expose the safe all-category default.
        for item in tool_schemas:
            if item["function"]["name"] == "search_sections":
                item["function"]["parameters"].get("properties", {}).pop("category", None)
    decision = decide_llm.chat(decision_messages, tool_schemas)
    if not decision.tool_calls:
        print(f"[2] LLM TOOL DECISION  : (no tool requested; content={decision.content!r})")
        if strict:
            # A generic one-shot retrieval fallback prevents an empty/ungrounded
            # answer when the model fails to emit a native tool call.
            call = ToolCall("search_sections", {"query": question, "top_k": 8})
            print(f"[2] APPLICATION FALLBACK: search_sections({call.arguments})")
        else:
            print("    ^ ungrounded answer: this is exactly what RAG is meant to prevent")
            return
    else:
        if len(decision.tool_calls) > 1:
            print(f"    {len(decision.tool_calls)} calls requested; one-shot Part C executes only the first")
        call = decision.tool_calls[0]
        print(f"[2] LLM TOOL DECISION  : {call.name}({call.arguments})")

    if strict and call.name == "search_sections" and isinstance(call.arguments, dict):
        # A model-selected category and a narrow, paraphrased query both caused
        # missed evidence. Preserve its query while adding the original question,
        # search across categories, and broaden top_k for this single call.
        args = dict(call.arguments)
        model_query = str(args.get("query", "")).strip()
        if question.casefold() not in model_query.casefold():
            args["query"] = f"{model_query}; {question}" if model_query else question
        args["top_k"] = max(8, int(args.get("top_k", 3)))
        removed = args.pop("category", None)
        print(f"[2] APPLICATION GUARD  : effective query={args['query']!r}, top_k={args['top_k']}, "
              f"category filter removed={removed!r}; searching all categories")
        call = ToolCall(call.name, args)

    # [3] MCP tool invocation, executed by the application
    obs = await toolbox.execute(call)
    print(f"[3] MCP TOOL INVOCATION: tools/call '{call.name}' -> {obs.kind}, {len(obs.text)} chars")
    if strict and not obs.ok:
        print(f"[5] APPLICATION GUARD  : tool failed; {UNAVAILABLE_MESSAGE}")
        return

    # [4] retrieved context
    sources = [line for line in obs.text.splitlines() if line.startswith("[") and "source:" in line]
    print("[4] RETRIEVED CONTEXT  :")
    print(f"      {len(obs.text)} characters; source headers: {sources or ['(none)']}")
    print("      " + obs.text.replace("\n", "\n      "))

    # [5] LLM response grounded in the context
    prompt = prompt_template.format(context=obs.text, question=question)
    reply = answer_llm.chat([{"role": "user", "content": prompt}], [],
                            response_format=STRICT_OUTPUT_SCHEMA if strict else None).content
    if strict:
        print(f"[5] RAW STRUCTURED RESPONSE: {reply}")
    if strict:
        try:
            payload = json.loads(reply)
            answer = payload["answer"].strip()
            details = payload["details"]
            citations = set(payload["citations"])
            if not isinstance(payload["not_in_documents"], bool) or not isinstance(details, list) \
                    or any(not isinstance(item, str) for item in details):
                raise ValueError("invalid not_in_documents/details types")
        except (ValueError, TypeError, KeyError) as exc:
            print(f"[5] APPLICATION GUARD  : invalid structured answer ({exc}); {UNAVAILABLE_MESSAGE}")
            return
        if payload["not_in_documents"] or answer == "NOT_IN_DOCUMENTS":
            print(f"[5] LLM RESPONSE       : NOT_IN_DOCUMENTS  -> app shows: {UNAVAILABLE_MESSAGE}")
        else:
            retrieved = set(re.findall(r"source:\s+([\w.-]+\.txt)", obs.text))
            if not answer or not details:
                print(f"[5] APPLICATION GUARD  : structured answer omitted a complete answer/details; {INCOMPLETE_MESSAGE}")
            elif not citations or citations - retrieved:
                print(f"[5] APPLICATION GUARD  : citation check failed; cited={sorted(citations)} "
                      f"retrieved={sorted(retrieved)}; {UNAVAILABLE_MESSAGE}")
            else:
                print(f"[5] CITATION CHECK     : cited={sorted(citations)} retrieved={sorted(retrieved)}")
                print(f"[5] LLM RESPONSE       : {answer} {' '.join(details)}")
    else:
        print(f"[5] LLM RESPONSE       :\n    " + reply.replace("\n", "\n    "))


async def main(args) -> None:
    if args.max_distance is not None:
        os.environ["RAG_MAX_DISTANCE"] = str(args.max_distance)        # picked up by the server process
    server = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ),
                                   cwd=str(Path(__file__).resolve().parents[2]))
    decide_llm = make_llm(model=args.model, think=True, num_predict=1024)
    answer_llm = make_llm(model=args.model, think=False, num_predict=256)
    template, strict = (STRICT_PROMPT, True) if args.prompt == "strict" else (BASIC_PROMPT, False)
    print(f"LLM: {decide_llm.model} | answer prompt: {args.prompt} | max-distance: {args.max_distance}")
    if os.environ.get("RAG_LLM_PROVIDER") == "openai":
        print("Inference: hosted OpenAI, low reasoning effort; MCP and retrieval run locally.")
    else:
        print("Inference: CPU-only (num_gpu=0), num_ctx=4096, temperature=0.1, "
              "decision num_predict=1024, answer num_predict=256, timeout=900s, parallel=1; "
              "think=True for tool choice, structured think=False answer")

    async with stdio_client(server, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            toolbox = MCPToolbox(session)
            await toolbox.load()
            print("tools from server:", list(toolbox.tools))
            print("\n######## ANSWERABLE QUESTIONS (point 13) ########")
            for q in ANSWERABLE:
                await ask(q, session, toolbox, decide_llm, answer_llm, template, strict)
            print("\n\n######## QUESTIONS NOT IN THE DOCUMENTS (point 15) ########")
            for q in NOT_IN_DOCUMENTS:
                await ask(q, session, toolbox, decide_llm, answer_llm, template, strict)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--prompt", choices=["basic", "strict"], default="basic")
    ap.add_argument("--max-distance", type=float, default=None)
    asyncio.run(main(ap.parse_args()))
