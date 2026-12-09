# Part B — Expose Retrieval Through MCP

## Scope and architecture

Part B was executed only; no Part C or D experiment scripts were run, and Ollama was not started. The implementation and evidence use the project's existing `.venv`, the locally cached real `intfloat/multilingual-e5-small` embedding model, and the existing persistent ChromaDB `documents` and `sections` collections. `RAG_EMBEDDING_BACKEND=e5` and `HF_HUB_OFFLINE=1` were set for every run. No reindexing or assignment data changes were made.

`src/server/main.py` creates `MCPServer("rag-search-server")` and registers the four decorated tools. It loads the existing ChromaDB collections lazily. The server's protocol transport is stdio: the child process reads protocol messages from stdin and writes protocol messages to stdout; logging/progress goes to stderr. The Python SDK client is `ClientSession` inside `stdio_client`; the scripts spawn the server as a child process.

MCP standardizes discovery and invocation: clients can initialize, discover tool descriptions/input schemas, and invoke named tools over a known protocol. MCP is not the semantic search engine. E5 computes embeddings and ChromaDB stores/searches vectors by cosine distance. In this code, `search` queries whole-file vectors and `search_sections` queries the section vectors with an E5 `query: ` prefix; the index already contains the corresponding `passage: ` text. `list_documents` and `get_document` perform ChromaDB reads by IDs rather than semantic retrieval.

## Raw JSON-RPC lifecycle (requirements 6–7)

`steps/02_mcp_raw.py` manually writes one JSON object per newline and reads one JSON response per line. `assignment/part_b/b1_raw_jsonrpc_trace.py` labels the lifecycle and saves the sanitized full trace in `b1_trace.json`.

- **Initialize:** request uses JSON-RPC `id: 1`, method `initialize`, protocol version `2025-06-18`, empty client capabilities, and client info `raw-trace-client` version `0.1.0`. The response carries `id: 1`, so it correlates with the request. It identifies server `rag-search-server`, agrees on protocol `2025-06-18`, and advertises `tools.listChanged=false`, `prompts.listChanged=false`, `resources.listChanged=false`, `resources.subscribe=false`, plus empty `experimental` capabilities.
- **Initialized notification:** `notifications/initialized` has no `id`, so it is a notification and no response is expected or read.
- **Discovery:** `tools/list` request uses `id: 2`; response uses `id: 2` and returns all four tools, descriptions, JSON Schema inputs, and output schemas.
- **Invocation:** `tools/call` request uses `id: 3` and names `search_sections`; the response also uses `id: 3`. The client/server trace is preserved in `b1_trace.json`; the response is a text content block with `isError: false`.
- **Error probes:** calls use IDs 4 and 5 and their responses preserve those IDs. See error analysis below.

The SDK `ClientSession.initialize()` on this installed MCP SDK negotiated protocol `2025-11-25` for its own runs. The raw script deliberately announces `2025-06-18` and the server accepts and echoes it. These are different supported negotiated versions, not mismatched IDs or failed handshakes.

## SDK client/server and exposed tools (requirements 8–9)

`src/server/main.py` is the server. `steps/03_mcp_sdk.py` and `assignment/part_b/b2_sdk_client_server.py` are clients. The SDK manages subprocess stdio, JSON serialization, request IDs/correlation, initialization, the initialized notification, schema decoding, and typed result objects. The raw client does those protocol steps explicitly; with the SDK, the application calls `initialize()`, `list_tools()`, and `call_tool()`.

The actual `tools/list` schemas and descriptions are saved in `part_b_all_tools_actual_results.txt`. Summary:

| Tool | Arguments/schema | Description and behavior |
|---|---|---|
| `search` | Required `query: string`; optional `top_k: integer` (default 5) | Coarse whole-file semantic search; returns source and cosine distance with full file contents. |
| `search_sections` | Required `query: string`; optional `top_k: integer` (default 3), `category: string` (default empty) | Preferred precise section search; returns source, section, category, distance, and focused text. The server accepts categories `menu`, `dietary`, `visiting`, `about`, `staff`; an unsupported nonempty category returns an explanatory tool result. The advertised schema types `category` as a string rather than an enum. |
| `list_documents` | No arguments | Lists searchable document IDs. |
| `get_document` | Required `name: string` | Retrieves the complete document by exact file name. |

Descriptions, all properties, required lists, and defaults were inspected directly from the actual SDK discovery response, not inferred from function names.

## Actual tool invocation results

All four were called through an initialized real MCP SDK client against the existing collections. Full captured outputs are in `part_b_all_tools_actual_results.txt`.

- `search(query="flat white price", top_k=1)` returned `menu_drinks.txt` first at distance `0.20`, with the menu line Flat White `$4.00` and related espresso section content.
- `search_sections(query="oat milk", top_k=2)` returned `allergens.txt > WITHOUT MILK` first at `0.14`, stating oat and soy milk are available at no extra charge; the second result was a drinks section.
- `list_documents()` returned seven real source files: `allergens.txt`, `faq.txt`, `hours_access.txt`, `menu_drinks.txt`, `menu_food.txt`, `staff_handbook.txt`, and `story.txt`.
- `get_document(name="faq.txt")` returned the actual FAQ text, including the guest Wi-Fi, reservation, work, and payment details.

The separate traced `search_sections` invocation asks, “can I bring my dog onto the terrace”. It returns `faq.txt > ANIMALS` (distance 0.13), whose actual section says dogs are welcome on the terrace and not inside. The exact request and matching response `id: 3` are in the sanitized JSON-RPC trace.

## Error handling and protocol distinction

The raw `tools/call` examples in `b1_trace.json` exercise the server's behavior:

1. Unknown name `book_table`, ID 4: server returns JSON-RPC `result` with content `Unknown tool: book_table` and `isError: true`.
2. `search_sections` with missing `query` and `top_k="many"`, ID 5: server returns JSON-RPC `result` with a Pydantic validation message for the missing required query and invalid integer. `isError` is true.

Both are valid `tools/call` protocol requests whose tool execution failed. Neither response has a top-level JSON-RPC `error` member; these are in-band MCP tool errors, not malformed JSON-RPC envelopes/protocol errors. IDs still correlate normally. The separate `src/agent/mcp_tools.py` validates arguments locally before making a call, coerces numeric strings like `"1"` when valid, and converts unknown tools or schema problems to `Observation` values. I exercised that existing action layer without an LLM: unknown name was classified `unknown_tool`, missing/wrong arguments `bad_arguments`, and the valid string `top_k` call was coerced and returned the grounded ANIMALS text. Captured in `part_b_client_error_handling.txt`. This was a direct toolbox check, not a Part D agent run.

## Requirement coverage (points 6–11)

The project README's requirement crosswalk maps points 6–7 to raw JSON-RPC, 8–9 to the SDK/server/tools, 10 to the sanitized trace, and 11 to MCP-versus-tool functionality. This run covers them as follows:

| Point | Coverage/evidence |
|---|---|
| 6 | Raw JSON-RPC lifecycle, initialization, protocol/capabilities, notification, tools/list, tools/call, IDs: `part_b_step02_mcp_raw.txt`, `part_b_b1_raw_jsonrpc_trace.txt`. |
| 7 | Stdio transport and explicit request/response pairing are shown in both raw runs and explained above. |
| 8 | SDK run identifies `rag-search-server`, the SDK client, negotiated protocol, and its lifecycle: `part_b_step03_mcp_sdk.txt`, `part_b_b2_sdk_client_server.txt`. |
| 9 | Four tools, descriptions, required/optional fields, types and defaults, and real calls: `part_b_all_tools_actual_results.txt`. |
| 10 | Sanitized, ID-preserving success request/response and error traces: `b1_trace.json`. |
| 11 | MCP standardizes discovery/invocation; E5 plus ChromaDB perform embeddings and vector retrieval. This separation and the execution path are described above. |

## Limitations and observations

The assignment PDF is present one directory above the project, but this terminal has no PDF text extractor installed (pypdf, PyMuPDF, and pdftotext were unavailable), and the browser would not open a local-file URL. The Part B point mapping below was therefore cross-checked against the project README_ASSIGNMENT.md numbered-points table and the user-provided checklist; check the PDF wording manually if its rubric differs from that project crosswalk. The demo corpus has seven small documents; these checks establish the transport, registration, and grounded retrieval behavior for this corpus, not general retrieval quality. Whole-file `search` returns substantially more text than section search. The SDK schema advertises `category` as any string, while the implementation supports only five known categories and reports unsupported values as tool results. Raw protocol version is fixed by the teaching client; SDK-selected protocol differs as reported above. Tool failures are surfaced as `isError` results, while the agent action layer (not an LLM run here) turns them into readable observations. No performance benchmarking or LLM inference was needed for Part B.

## Reproduction commands

Run from the project root in PowerShell. These use the already installed `.venv`, existing ChromaDB collections, and local cached E5 weights. The `uv` executable was present but inaccessible to this terminal (`Access is denied`), so `steps/02_mcp_raw.py` and `steps/03_mcp_sdk.py` were minimally adjusted to launch the server with `sys.executable`, ensuring it is the same virtual environment. No dependency install or reindex was performed.

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:RAG_EMBEDDING_BACKEND = 'e5'
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe steps\02_mcp_raw.py 2>&1 | Tee-Object evidence\part_b_step02_mcp_raw.txt
.\.venv\Scripts\python.exe steps\03_mcp_sdk.py 2>&1 | Tee-Object evidence\part_b_step03_mcp_sdk.txt
.\.venv\Scripts\python.exe assignment\part_b\b1_raw_jsonrpc_trace.py 2>&1 | Tee-Object evidence\part_b_b1_raw_jsonrpc_trace.txt
.\.venv\Scripts\python.exe assignment\part_b\b2_sdk_client_server.py 2>&1 | Tee-Object evidence\part_b_b2_sdk_client_server.txt
```

