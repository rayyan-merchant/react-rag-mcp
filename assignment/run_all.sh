#!/usr/bin/env bash
# Runs every part of the assignment and saves the real terminal output to evidence/.
# Needs: model downloaded (first run ~470 MB) and Ollama running with the model pulled:
#     ollama pull qwen3:1.7b        (or: export OLLAMA_MODEL=qwen3:4b for a stronger agent)
# Docker users: prefix each `uv run` with `docker compose exec app`.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p evidence
run() { local name=$1; shift; echo; echo ">>>>>> $name"; "$@" 2>&1 | tee "evidence/$name.txt"; }

uv sync
run 00_index              uv run python -m server.indexer

# Part A
run a0_starter_step1      uv run python steps/01_chromadb.py
run a1_walkthrough        uv run python assignment/part_a/a1_rag_pipeline_walkthrough.py
run a2_improvement        uv run python assignment/part_a/a2_improvement_eval.py

# Part B
run b0_starter_step2_raw  uv run python steps/02_mcp_raw.py
run b0_starter_step3_sdk  uv run python steps/03_mcp_sdk.py
run b1_raw_trace          uv run python assignment/part_b/b1_raw_jsonrpc_trace.py     # also writes evidence/b1_trace.json
run b2_sdk                uv run python assignment/part_b/b2_sdk_client_server.py

# Part C
run c0_starter_step4_rag  uv run python steps/04_rag.py
run c1_basic_prompt       uv run python assignment/part_c/c1_rag_llm_demo.py --prompt basic
run c1_strict_prompt      uv run python assignment/part_c/c1_rag_llm_demo.py --prompt strict
run c2_calibrate          uv run python assignment/part_c/calibrate_threshold.py

# Part D
run d1_challenge          uv run python -m agent.main --trace evidence/d_trace_challenge.json
run d2_single_call        uv run python -m agent.main "What time does the cafe open on Sunday?" --trace evidence/d_trace_simple.json
run d3_unanswerable       uv run python -m agent.main "Do you sell gift cards?" --trace evidence/d_trace_unanswerable.json

run z_tests               uv run pytest tests/test_chunker.py tests/test_react_agent.py -v
echo; echo "Done. Everything is in evidence/ - paste/screenshot from there into the report."
