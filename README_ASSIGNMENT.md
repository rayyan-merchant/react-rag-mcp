# The Wandering Kettle – Knowledge Assistant (RAG + MCP + ReAct)

AI Engineering practical assignment. Built on `t-ishii66/mcp-rag-from-scratch`; the starter's files are
kept, and everything below is **added or changed** on top of it.

## What was added / changed

| Path | Status | Purpose |
|---|---|---|
| `src/server/chunker.py` | new | Section-level chunking + metadata (Part A improvement) |
| `src/server/embeddings.py` | new | Embedding selector: real E5 model (default) or offline test fallback |
| `src/server/indexer.py` | changed | Also builds the `sections` collection next to the baseline `documents` one |
| `src/server/main.py` | changed | New MCP tool `search_sections` (top_k, category filter, relevance gate) |
| `src/server/config.py` | changed | Collection names, optional `RAG_MAX_DISTANCE` |
| `src/agent/` | new | **Part D**: `llm.py` (Ollama wrapper), `mcp_tools.py` (validate + execute MCP calls), `react_agent.py` (the loop), `main.py` (CLI) |
| `assignment/part_a/` | new | `a1` pipeline walkthrough, `a2` improvement comparison, `eval_set.py` (15 hand-labelled questions) |
| `assignment/part_b/` | new | `b1` raw JSON-RPC trace, `b2` SDK client/server/tools |
| `assignment/part_c/` | new | `c1` LLM+RAG demo (basic vs strict prompt), `calibrate_threshold.py` |
| `tests/test_chunker.py`, `tests/test_react_agent.py` | new | 20 tests; agent tests use the **real MCP server** and a scripted LLM |
| `assignment/run_all.sh` | new | Runs everything and saves real output to `evidence/` |

## Setup

```bash
# 1. Ollama + model (the starter's LLM)
ollama pull qwen3:1.7b              # optional stronger agent: ollama pull qwen3:4b  &&  export OLLAMA_MODEL=qwen3:4b

# 2. Environment (as in the starter; Docker works too: prefix commands with `docker compose exec app`)
uv sync

# 3. Build the index (downloads the ~470 MB embedding model on first run)
uv run python -m server.indexer

# 4. Run everything and capture evidence for the report / video
bash assignment/run_all.sh
```

Single commands: see the header of each script. The agent: `uv run python -m agent.main` (runs the assignment's
challenge request) or `uv run python -m agent.main "your question" --max-steps 8 --trace evidence/t.json`.

## Where each numbered point is covered

| Pt | Requirement | Where |
|---|---|---|
| 1–2 | Run vector DB example; load → embed → store → search | `steps/01_chromadb.py`, `assignment/part_a/a1_…py` (stages [1]–[4]) |
| 3 | ≥ 5 questions, retrieved docs, relevance | `a1_…py` stage [4/5] (6 questions, auto-checked against gold labels in `eval_set.py`) |
| 4 | Roles of embedding model / vector DB / similarity / top-K + semantic-vs-keyword example | report §2; `a1_…py` stage [6] |
| 5 | Improvement implemented + compared | `src/server/chunker.py`, `a2_improvement_eval.py` (file hit, section hit, MRR, context size, focus) |
| 6–7 | Raw JSON-RPC; initialization, `tools/list`, `tools/call` | `steps/02_mcp_raw.py`, `assignment/part_b/b1_…py` (labelled phases) |
| 8–9 | SDK run; server, client, ≥ 2 tools | `steps/03_mcp_sdk.py`, `b2_…py` (4 tools) |
| 10 | Traced, sanitized tool call | `b1_…py` → `evidence/b1_trace.json` |
| 11 | MCP vs the tool's functionality | report §3 |
| 12–14 | LLM + RAG, 5 questions, sequence | `steps/04_rag.py`, `assignment/part_c/c1_…py` (stages [1]–[5]) |
| 15 | Question not in the documents + safeguard | `c1_… --prompt strict`, `--max-distance`, `calibrate_threshold.py` |
| 16–19 | ReAct loop, app executes tools, history, max steps, error handling | `src/agent/react_agent.py`, `mcp_tools.py`; tested in `tests/test_react_agent.py` |
| 20 | Grounded final answer: confirmed vs missing, no invention | system prompt + citation check in `react_agent.py` |

## Design decisions worth explaining in the demo

* **No agent framework.** `run_react()` is a plain `while` loop; the LLM only *requests* tools, `MCPToolbox.execute()` runs them.
* **Errors are observations, not exceptions.** Unknown tool, bad arguments, server `isError`, timeout → text the LLM reads and corrects on the next iteration. (MCP itself reports tool failures in-band as `result.isError: true`, not as a JSON-RPC error – visible in `b1_trace.json` phase 4.)
* **Guards against ungrounded answers:** answer-before-any-evidence is rejected, repeated identical calls are not re-run, cited files must have been retrieved, `MAX_STEPS` ends in a deterministic safe message.
* **Baseline kept.** The starter's `search` tool still exists so baseline vs improvement is a fair comparison on identical data.

## Known limitations (state these honestly in the report)

* The agent cannot *prove* it has "enough evidence"; it relies on the model's judgement plus the guards above.
* `qwen3:1.7b` is small; tool selection and stopping can be unreliable. Try `OLLAMA_MODEL=qwen3:4b` and report which you used.
* `RAG_EMBEDDING_BACKEND=hashing` is an **offline lexical stand-in** for plumbing tests only. Never use it for results.
* Tests that need the real model/Ollama (`test_chromadb.py`, `test_integration.py`, two ranking tests in `test_mcp_server.py`) need network access to Hugging Face / a running Ollama.
