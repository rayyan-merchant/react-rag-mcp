# Wandering Kettle

A café knowledge assistant built in four stages, from semantic search to a Python ReAct agent that checks retrieved evidence before answering.

**Rayyan · 23K-0073** · AI Engineering · Practical Assignment 3

[![Report PDF](https://img.shields.io/badge/Report-PDF-1D625B?style=for-the-badge)](report/Wandering-Kettle-Report.pdf)
[![Experiment results](https://img.shields.io/badge/Experiment-Results-173444?style=for-the-badge)](evidence/model_comparison_report.md)
[![Video demo](https://img.shields.io/badge/Video-Demo-C38B43?style=for-the-badge)](https://drive.google.com/file/d/1X0hrEtKza0FZ31grpdBa9w0OUW5ByrX1/view?usp=sharing)
<!-- Replace the image-only Video Demo badge with a Markdown link when the recording is uploaded. -->

## What each stage shows

| Part | Implementation | Evidence |
| --- | --- | --- |
| **A · Retrieval** | E5 embeddings and cosine search over 7 documents and 35 sections | [Chunking evaluation](evidence/part_a_a2_improvement_eval.txt) |
| **B · MCP** | Raw JSON-RPC and SDK clients discover and call the same tools over stdio | [Protocol trace](evidence/b1_trace.json) |
| **C · One-shot RAG** | A single retrieval round followed by an answer grounded in returned passages | [Local run](evidence/part_c_strict.txt) · [Sol run](evidence/part_c_sol_strict_responses.txt) |
| **D · ReAct** | The model chooses a tool, reads the result, and decides again until it can answer or reaches a limit | [Sunday trace](evidence/d_trace_sol_simple_retry.json) · [Challenge trace](evidence/d_trace_sol_challenge.json) |

Section retrieval found all 15 labeled targets at top 1 in this corpus. Sol completed 4 of 5 answerable Part C questions and abstained on both unavailable questions. In Part D it answered the Sunday-hours question after one tool call and completed the challenge after three sequential calls. The [comparison](evidence/model_comparison_report.md) also records the local Qwen challenge failures and differences between runs.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root. The first index build downloads the public multilingual E5 model. The commands below use PowerShell.

```powershell
uv sync --frozen
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:RAG_EMBEDDING_BACKEND = 'e5'
uv run --frozen python -m server.indexer
```

**Local inference.** Start [Ollama](https://ollama.com/download), then run `ollama pull qwen3:4b`. That model is the default. For the local starter example, run `uv run --frozen python steps/04_rag.py`.

**Hosted inference.** To reproduce the Sol runs, copy `.env.example` to `.env`, fill in your API key, and set `$env:RAG_LLM_PROVIDER = 'openai'`. Model requests send retrieved text to OpenAI. Embeddings, indexing, and MCP tool execution stay local. Remove the environment variable to return to Ollama.

```powershell
uv run --frozen python -m assignment.part_c.c1_rag_llm_demo --prompt strict
uv run --frozen python -m agent.main 'What time does the cafe open on Sunday?' --decision-mode planning --max-steps 8
uv run --frozen python -m agent.main --decision-mode planning --max-steps 8
```

The last command runs the assignment challenge. See the [reproduction guide](README_ASSIGNMENT.md) for Parts A and B, test commands, and trace export.

Based on [MCP RAG from Scratch](https://github.com/t-ishii66/mcp-rag-from-scratch).
