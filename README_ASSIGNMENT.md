# Reproduction guide

Run from the repository root after following [setup](README.md). These commands use PowerShell and the frozen environment.

## A · Retrieval

```powershell
uv run --frozen python steps/01_chromadb.py
uv run --frozen python assignment/part_a/a1_rag_pipeline_walkthrough.py
uv run --frozen python assignment/part_a/a2_improvement_eval.py
```

## B · MCP over stdio

```powershell
uv run --frozen python steps/02_mcp_raw.py
uv run --frozen python steps/03_mcp_sdk.py
uv run --frozen python assignment/part_b/b1_raw_jsonrpc_trace.py
uv run --frozen python assignment/part_b/b2_sdk_client_server.py
```

The raw trace script writes to `evidence/b1_trace.json`. If you want to preserve the committed capture in your checkout, run the script in a separate checkout.

## C · One-shot RAG

```powershell
uv run --frozen python steps/04_rag.py
uv run --frozen python -m assignment.part_c.c1_rag_llm_demo --prompt basic
uv run --frozen python -m assignment.part_c.c1_rag_llm_demo --prompt strict
uv run --frozen python assignment/part_c/calibrate_threshold.py
```

The starter script uses Ollama. The evaluation runner also supports the optional OpenAI backend described in the README.

## D · ReAct and regression tests

```powershell
uv run --frozen python -m agent.main --decision-mode planning --max-steps 8 --trace challenge-reproduction.json
$env:RAG_CHROMA_PATH = Join-Path $env:TEMP ('wandering-kettle-tests-' + [guid]::NewGuid())
uv run --frozen pytest -q
Remove-Item Env:RAG_CHROMA_PATH
```

The isolated Windows test capture recorded 46 passes and two indexer cleanup failures caused by an open Chroma file. All ReAct tests passed. See the [test capture](evidence/part_d_pytest_final_loopfix.txt).

The phase summaries index the full local experiment archive by filename. This repository includes representative captures for each part and both inference backends.
