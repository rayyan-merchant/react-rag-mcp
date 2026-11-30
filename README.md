# Wandering Kettle: Local RAG + MCP

A Python learning project that builds a local retrieval-augmented assistant for the fictional Wandering Kettle café. It demonstrates vector search, MCP tool discovery/invocation, and a plain Python ReAct loop. Local inference uses Ollama; no cloud API is required.

## Stack

- Python 3.11+ managed with `uv`
- Ollama with `qwen3:4b` for local CPU inference
- `intfloat/multilingual-e5-small` embeddings
- ChromaDB for persistent whole-document and section collections
- MCP Python SDK over stdio

## Setup (Windows PowerShell)

Install Python 3.11+, `uv`, and [Ollama](https://ollama.com/download). Then from the project directory:

```powershell
uv sync --frozen
ollama pull qwen3:4b

$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:OLLAMA_MODEL = 'qwen3:4b'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
uv run --frozen python -m server.indexer
```

The first indexing run downloads the public E5 embedding model (about 470 MB). Keep `RAG_EMBEDDING_BACKEND=e5` (the default) for real semantic retrieval. The optional `hashing` backend is only for offline plumbing tests and is not equivalent to E5.

## Run the examples

```powershell
uv run --frozen python steps/01_chromadb.py
uv run --frozen python assignment/part_a/a1_rag_pipeline_walkthrough.py
uv run --frozen python assignment/part_a/a2_improvement_eval.py
uv run --frozen python assignment/part_b/b1_raw_jsonrpc_trace.py
uv run --frozen python assignment/part_b/b2_sdk_client_server.py
uv run --frozen python assignment/part_c/c1_rag_llm_demo.py --prompt basic
uv run --frozen python assignment/part_c/c1_rag_llm_demo.py --prompt strict
```

Run the ReAct CLI with a question:

```powershell
uv run --frozen python -m agent.main "What time does the cafe open on Sunday?" --max-steps 8
```

`--decision-mode` supports `native`, `json-schema`, and the experimental `planning` mode. The loop, MCP execution, observation history, validation, and iteration limits are visible in `src/agent/`; no agent framework hides them.

## Tests

Use a separate Chroma path because the test fixture rebuilds its database:

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:RAG_EMBEDDING_BACKEND = 'e5'
$env:RAG_CHROMA_PATH = Join-Path $env:TEMP 'wandering-kettle-test-chroma'
uv run --frozen pytest -q tests/test_chunker.py tests/test_mcp_server.py tests/test_react_agent.py
```

## Project map

- `data/documents/` — café source documents
- `src/server/` — E5/Chroma indexing, chunking, and MCP tools
- `src/agent/` — Ollama wrapper, MCP toolbox, and ReAct loop
- `steps/` — small pipeline and protocol examples
- `assignment/part_a`–`part_c/` — retrieval, MCP, and one-shot LLM/RAG experiments
- `tests/` — unit and local MCP integration tests
- `evidence/` — captured experiment outputs and phase summaries

## Status and limitations

Parts A–C have recorded experiment evidence in `evidence/`. Part D demonstrates the iterative agent architecture and has passing control-flow tests, but the real Qwen3:4b challenge and simple-hours runs did not meet factual-grounding requirements. The latest Part D summary records the failures and limitations; the live challenge is not represented as successful. CPU inference is slow on this 16 GB laptop, so run model experiments sequentially.

See [evidence/part_a_summary.md](evidence/part_a_summary.md), [evidence/part_b_summary.md](evidence/part_b_summary.md), [evidence/part_c_summary.md](evidence/part_c_summary.md), and [evidence/part_d_summary.md](evidence/part_d_summary.md) for results and reproducible commands.

