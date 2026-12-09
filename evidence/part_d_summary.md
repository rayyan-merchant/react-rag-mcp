# Part D — Iterative ReAct Agent

## Outcome

The explicit Python ReAct loop and automated safeguards are implemented and tested, but the required **real-model demonstrations did not meet the factual-grounding criteria**. The exact challenge produced three distinct model-selected MCP actions and then a final answer, but the final answer materially confused seating with outlets and omitted requested animal/allergen details. The simple-hours run also failed: it did not retrieve the hours section and inferred 7:00 AM from an unrelated staff note. These are preserved as results, not rewritten. Part D is **not ready for the report/video demonstration** until those live-model failures are addressed.

All calls used local Qwen3:4b on CPU, the cached real E5 model, existing ChromaDB collections, and the actual MCP server. No cloud APIs, mock model responses in the demonstrations, new models, or Part A/B/C reruns were used. The unit tests use ScriptedLLM only for deterministic control-flow tests, as allowed.

## Architecture and implementation

`src/agent/react_agent.py` is a plain Python `while` loop; no agent framework hides the control flow:

1. The model receives the user conversation and the discovered MCP tool names/schemas.
2. On each LLM iteration it selects one tool plus arguments, or returns a final answer.
3. The Python application validates arguments and invokes the tool through `MCPToolbox` / MCP stdio.
4. The actual tool observation is appended to message history; the model sees it on the next decision.
5. The model can select another complementary search or stop. The application checks citations against retrieved files, applies a maximum iteration limit, and returns a safe response on certain failures.

Native Ollama tool selection was tried first. On the exact challenge, Qwen returned free text twice without a tool call; the loop rejected the first early answer and then safely stopped as ungrounded. The corrected real-model demonstration therefore uses Ollama JSON Schema-constrained **LLM action selection**. The schema distinguishes `call_tool` from `final`; the discovered names and input argument schemas are included in the model prompt. Python parses the JSON, validates it, executes one action, and passes the result back as an observation. The model, not a scripted sequence, chose each action. If native mode emits multiple calls in one decision, the application executes only the first and asks the model again after the observation.

The loop also tracks every LLM decision separately from tool steps, including rejected final answers, malformed structured actions, and LLM errors. Observations have a 4,000-character per-call cap with an explicit truncation marker; full accepted observations are retained in the JSON trace. History has a 13,000-character safety cap: the agent stops with a clear warning rather than silently dropping earlier evidence. Duplicate calls are returned to the model as readable observations. Tool names and arguments are validated by `MCPToolbox`; tool errors, malformed arguments, and duplicates are represented in the next-turn history.

Citation validation rejects a confirmed answer citing an unretrieved file, and a confirmed heading with no citation to any retrieved file. One targeted correction is allowed within the existing iteration limit. These checks establish source membership only: they **do not prove that the cited passage supports the claim**. The real demonstrations expose that limitation.

## Real challenge trace

Exact request: “I'm planning to visit the café with my cat. Can I sit outside, what food options are available, and are there any allergy considerations I should know about?”

| Decision iteration | LLM-selected action / next decision | Actual retrieval and assessment |
|---:|---|---|
| 1 | `search_sections(query="outside seating", top_k=3, category="")` | Returned FAQ POWER OUTLETS, reservations, and location. This did **not** retrieve the animal/terrace policy; retrieval failed for the requested seating/pet topic. |
| 2 | `search_sections(query="food options", top_k=3, category="")` | Returned menu ALL DAY PLATES and SANDWICHES plus allergens WITHOUT MILK. Food examples were grounded in these passages. |
| 3 | `search_sections(query="allergy considerations", top_k=3, category="")` | Returned allergens NUTS, EGGS, and PLEASE TELL US. It did not return WITHOUT WHEAT or A NOTE ON THE KITCHEN. |
| 4 | LLM chose `final` | No additional tool call. The final answer was accepted by the then-current validator, but manual review found it factually incomplete and partly unsupported. |

The actual generated final answer is preserved in `evidence/part_d_challenge.txt` and the full per-decision/tool response trace in `evidence/d_trace_challenge.json`. In substance, it incorrectly labeled the six window-bench sockets as “outside seating,” omitted the dog/terrace/cat distinction, and did not cover wheat or the general shared-preparation/traces warning. It did correctly list several meal and sandwich examples, mention almond paste/shared pastry surfaces, egg items, dairy-free sandwich/porridge, and advise telling the register. The answer lacked source citations. The actual sources say dogs are welcome on the small terrace but not inside; assistance animals are welcome anywhere; ordinary cats are not explicitly covered. The answer did not retrieve that passage and did not answer the cat question safely.

A first structured attempt (preserved as `part_d_challenge_schema_attempt1.txt` and `d_trace_challenge_schema_attempt1.json`) did retrieve the animal passage, menu passages, and some allergy passages, but Qwen stated that cats could sit outside and emitted an uncited answer. Citation validation rejected that draft; then the history safety budget stopped the run before correction. A focused follow-up compacted the tool catalog, raised the explicit history ceiling, and clarified that another animal’s policy does not establish cat policy. The second structured attempt is the final run above; it still failed factual coverage. No more challenge prompt-tuning runs were started.

The earlier native attempt is preserved in `part_d_challenge_native_attempt.txt` and `d_trace_challenge_native_attempt.json`; it safely stopped after two unsupported no-tool answers. Thus the traces retain unsuccessful, intermediate, and final versions separately.

The final challenge capture above predates the last citation-heading regex fix. That fix was covered by two targeted tests, but the model was not rerun afterward because the bounded live challenge attempt had already failed and further prompt/model cycles were to stop. The fix only catches missing citations; it does not verify that a cited passage entails a claim.

## Simple stopping case

The requested Sunday-hours question was run against the real model. It **did not stop after sufficient evidence**:

- Iteration 1 selected whole-file `search("cafe open time sunday")`, which returned menu and staff documents rather than `hours_access.txt`.
- Iteration 2 repeated the same call; duplicate detection prevented a second execution.
- Iteration 3 selected `search_sections` with invalid category `OPENING`; the server returned its readable “Unknown category” text as an ordinary successful MCP result.
- Iteration 4 searched the `staff` category and retrieved a staff arrival note (“Arrive forty minutes before the door opens”), which does not state the café opening time.
- Iteration 5 repeated that identical call and was marked duplicate.
- Iteration 6 returned “7:00 AM” by subtracting forty minutes from an unstated staff arrival time. It also said the Sunday opening time was not specifically in the documents, contradicting its own claim.

The source `hours_access.txt` says Sunday opens at **9:00 AM**; the agent never retrieved it. The final cited file was retrieved, but it did not support the 7:00 claim. This is a generation/grounding failure following tool-selection and retrieval failures. Full terminal output and trace are `evidence/part_d_simple.txt` and `evidence/d_trace_simple.json`.

The optional price comparison was skipped because the required challenge and simple stopping demonstrations did not succeed.

## One-shot RAG versus iterative ReAct

Part C made one LLM decision and executed at most the first requested tool call; the compound latte/croissant answer could miss evidence requiring another search. ReAct repeats the model decision after each actual observation, so it can search another topic, correct an invalid call, or stop when it judges the evidence sufficient. In these live runs, Qwen sometimes failed to choose a useful search, repeated calls, and treated a related passage as support for a different claim. Iteration enables recovery but does not guarantee that the agent recognizes missing evidence or that a citation entails a claim.

## Tests and verification

The selected automated suite covers chunking, MCP tools, and ReAct behavior, using a **separate temporary Chroma database** and real E5 embeddings. The production `chroma_db` was not used as the pytest fixture’s resettable database.

- `evidence/part_d_pytest.txt`: 28 passed before the latest focused changes.
- `evidence/part_d_pytest_final.txt`: 30 passed after one-action-per-iteration and context-budget changes.
- `evidence/part_d_pytest_schema_switch.txt`: 31 passed after JSON Schema action selection was added (747.62 s).
- After fixing the `CONFIRMED`-heading citation edge case discovered in the final live challenge, `evidence/part_d_pytest_citation_guard.txt`: 2 targeted tests passed. They cover citations to unretrieved files and uncited `CONFIRMED` headings without a colon.

The 31-test suite verifies multiple tool observations passed to later decisions, one-call stopping behavior, invalid tool names, malformed arguments, tool exceptions, duplicate calls, premature final rejection, citation validation, max iteration stopping, LLM failure, and explicit context-limit stopping. It proves the Python control flow with the test double and real MCP server; it does not establish that Qwen will make correct live decisions. The final real challenge and simple case demonstrate the remaining live-model failures.

## Runtime and memory

- Model and inference: Ollama `qwen3:4b` Q4_K_M, `num_gpu=0`, `num_ctx=4096`, temperature 0.1, `think=false`, one parallel request and one loaded model. `ollama ps` showed `3.2 GB`, `100% CPU`, runner `llamacpp`, context 4096.
- RAM total reported by Windows: 15.44 GiB. Available RAM was 4.06 GiB before the corrected challenge run and 3.37 GiB after the real runs; those are point-in-time samples, not peak measurements. No user applications were terminated.
- Exact per-run elapsed time, Ollama prompt-evaluation/generation durations, and tokens/second were not captured by the current wrapper, so this evidence does not claim numeric values for them. The sequential console runs each took multiple minutes on CPU. Add timing/usage metrics to the wrapper before claiming per-run performance.
- There is no arbitrary retrieval-distance cutoff and no GPU path enabled.

## Changed files

- `src/agent/react_agent.py`: concise decision prompt; one selected action executed per iteration; full decision/observation trace; native or structured action mode; action schema validation; citation and missing-citation rejection; safe bounded history; duplicate and max-step safeguards.
- `src/agent/llm.py`: optional JSON Schema response format in the Ollama LLM protocol/wrapper and ScriptedLLM test interface.
- `src/agent/main.py`: `--decision-mode` selection and decision metadata in trace export.
- `tests/test_react_agent.py`: verifies the structured action path, one-action behavior on multi-call outputs, context cap and citation-retry behavior.
- New evidence files listed above and pytest captures. Prior Part A/B/C evidence was preserved.

No dependencies, assignment data, indexed production collections, or Part A/B/C implementations were changed. No framework was introduced.

## Reproduction commands

Run from the project root in PowerShell. The local Ollama service and cached E5 model must be available.

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:RAG_EMBEDDING_BACKEND = 'e5'
$env:OLLAMA_MODEL = 'qwen3:4b'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'

# Required challenge; structured mode was used after native tool selection failed
.\.venv\Scripts\python.exe -u -m agent.main --max-steps 8 --decision-mode json-schema --trace evidence\d_trace_challenge_reproduction.json 2>&1 | Tee-Object evidence\part_d_challenge_reproduction.txt

# Simple stopping case
.\.venv\Scripts\python.exe -u -m agent.main 'What time does the cafe open on Sunday?' --max-steps 8 --decision-mode json-schema --trace evidence\d_trace_simple_reproduction.json 2>&1 | Tee-Object evidence\part_d_simple_reproduction.txt

# Tests; this separate directory is reset by tests/conftest.py
$env:RAG_CHROMA_PATH = Join-Path $env:TEMP 'wandering-kettle-partd-pytest-chroma'
.\.venv\Scripts\python.exe -m pytest -q tests\test_chunker.py tests\test_mcp_server.py tests\test_react_agent.py
```

Native attempt reproduction uses the same command with `--decision-mode native` and a unique `*_native_reproduction` filename. The captured challenge attempts already in evidence are preserved.

## Assignment coverage

16. **Explicit Python ReAct loop:** implemented as the visible `while` loop in `run_react`; no orchestration framework.

17. **LLM action selection and Python execution:** both Ollama native calls and JSON Schema `call_tool`/`final` decisions are supported. The actual final experiment used JSON Schema; Python validates and executes the selected tool.

18. **Observation feedback and multiple calls:** observations are appended to persistent history and passed to the next decision. The structured challenge trace contains three distinct decisions that each selected and executed a different MCP search. However, the final answer was not grounded, so the successful-demonstration criterion is not met.

19. **History, limits, errors, duplicates:** covered by loop, MCPToolbox validation, bounded history/observations, max-step rule, traces, and tests. The real simple case also shows duplicate and invalid-category observations, though the model did not recover adequately.

20. **Evidence-grounded final response and missing information:** prompt and citation checks are implemented, but live Qwen failed this requirement in the challenge and simple case. Citation membership is not entailment checking; the unsupported 7:00 answer proves the limitation.

Additional demonstrations: the challenge had three genuine tool-action iterations followed by a final answer, but that answer failed manual factual assessment. The simple stopping test ran but did not stop simply or answer correctly. One-shot versus ReAct is documented above. A key limitation is Qwen3:4b's inconsistent query selection and factual attribution under 4096-token CPU constraints; a future improvement could add explicit evidence-coverage/entailment verification without hardcoding challenge facts or trusting citations alone.

## Readiness and demonstration guidance

The code path and unit-test coverage are ready for review; the **Part D report/video demonstration is not ready** because the live challenge answer and the simple Sunday-hours answer were wrong/incomplete. Show the preserved traces as failures only if the course accepts a failure analysis. Before recording a success demonstration, improve the agent’s retrieval targeting and fact-to-passage validation, then rerun the challenge and stopping case once and preserve both full traces. No Part D success is claimed here.



## Resumed Part D attempt (2026-11-30): catalog + planning + quote validation

This section supersedes the earlier “next work” suggestion only for the bounded resumed attempt. The simple-question gate failed, so the complex challenge was deliberately not run again.

### Diagnosis from saved traces

The previous live traces demonstrated distinct failures:

- Challenge: the model generalized “with my cat, can I sit outside” to “outside seating,” retrieving the unrelated POWER OUTLETS section. It then got menu and partial allergy coverage, stopped despite outstanding animal-policy and wheat/shared-kitchen needs, and treated an outlet passage as proof of outdoor seating.
- Earlier challenge attempt: the model retrieved the dog/terrace policy, then incorrectly inferred cats were allowed; citation-only checks did not catch the unsupported inference.
- Simple case: native and schema modes searched whole menu/staff files, repeated calls, used an invalid `OPENING` category, and inferred public opening time from an internal staff arrival instruction. Retrieved source membership did not mean the text supported the claim.

### Changes made in the resumed implementation

- `src/agent/main.py` builds a compact catalog from the actual `.txt` source files and `chunk_directory()` headings/categories. The catalog and MCP tool names/input schemas are included in planning mode. It supports direct `get_document` by exact catalog filename or semantic section search; the model chooses.
- `src/agent/react_agent.py` adds a planning decision mode. On the first structured LLM decision the model emits a minimal plan and selects one action. Later decisions receive the original question, prior tool observations, and an application-maintained coverage tracker. Needs are marked investigated from actual MCP responses; final decisions must cover each need with a confirmed quote-backed claim or explicitly label it unresolved/not documented. No evaluation-specific need strings, filenames or answer mappings are inserted at runtime.
- Structured final claims include a planned need ID, claim, source filename and excerpt. Python verifies that the source was retrieved and that the excerpt appears verbatim modulo whitespace normalization in a real observation. It rejects omitted coverage, fabricated excerpts and staff-category evidence for customer policy questions. This validates quotation/source support, not entailment, so manual review remains required.
- `src/agent/mcp_tools.py` now converts invalid category responses and missing named documents into readable error observations instead of treating them as successful evidence.
- `src/agent/llm.py` records Ollama per-call usage/duration fields. `src/agent/main.py` logs elapsed run time, the generated document catalog and those metrics in JSON traces.
- No Part A, B or C implementation, data, collections or evidence was changed. Old Part D failures remain preserved.

### Simple-question live gate: failed

The first planning-mode attempt (`evidence/part_d_simple_planning_attempt1.txt`, `evidence/d_trace_simple_planning_attempt1.json`) ended before model decision because Ollama rejected an empty enum in the first-turn schema. That was the one focused schema correction; the initial turn now accepts a string focus ID and validates it against the model-created plan in Python.

The single corrected retry (`evidence/part_d_simple_planning_retry.txt`, `evidence/d_trace_simple_planning_retry.json`) then exhausted the 8-iteration bound after **383.13 seconds**, with **zero MCP calls and zero retrieved documents**. All eight structured outputs failed validation because Qwen wrote `focus_id: "search"` (a tool name) rather than the planned need ID. Its first raw response created plan ID `"1"`, need `"open_time_sunday"`, but selected focus `"search"`; it also populated a hypothetical “[time]” claim, cited `allergens.txt` with only the heading “PLEASE TELL US” as its excerpt, and marked the need unresolved before any tool had been called. Later attempts repeated the invalid focus. The app did not execute those invalid actions or present the placeholder as an answer.

Aggregated actual Ollama counters across those eight failed calls: 11,564 prompt-evaluation tokens; 1,482 generated tokens; summed prompt-evaluation duration 100.84 seconds; summed generation duration 263.72 seconds. This is approximately **114.7 prompt tokens/s** and **5.62 generated tokens/s** over the Ollama-reported durations. Whole-run wall time was 383.13 seconds. It yielded no answer, so it is not a successful speed or correctness demonstration. The generated catalog in the trace correctly lists `hours_access.txt > WHEN WE ARE OPEN`, but the model did not follow it.

Because the simple question did not pass, the cat/food/allergy challenge was not run. This obeys the required gate and avoids spending more CPU time on the complex query after the bounded retry failed.

### Regression tests

The final isolated run is `evidence/part_d_pytest_planning_final.txt`: **35 passed in 280.11 seconds**. It used `RAG_CHROMA_PATH=%TEMP%\wandering-kettle-partd-pytest-chroma`, real cached E5 embeddings, and actual MCP server subprocesses for integration coverage. It includes focused tests for catalog exposure, planning-state tracking, exact quote validation, uncovered/uninvestigated information, staff-source rejection, and the existing invalid tool/arguments, tool errors, duplicates, early finals, citation checks, context/iteration limits and LLM failures. The production Chroma directory was not the resettable test database.

At the final check, `ollama ps` had no resident model; Windows reported 15.44 GiB RAM total and 7.41 GiB available. Earlier Part D real runs showed Qwen at 3.2 GB / 100% CPU / 4096 context. No applications were closed.

### Reproduction for the resumed version

From the project root in PowerShell:

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:RAG_EMBEDDING_BACKEND = 'e5'
$env:OLLAMA_MODEL = 'qwen3:4b'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
.\.venv\Scripts\python.exe -u -m agent.main 'What time does the cafe open on Sunday?' --max-steps 8 --decision-mode planning --trace evidence\d_trace_simple_planning_retry.json 2>&1 | Tee-Object evidence\part_d_simple_planning_retry.txt

$env:RAG_CHROMA_PATH = Join-Path $env:TEMP 'wandering-kettle-partd-pytest-chroma'
.\.venv\Scripts\python.exe -m pytest -q tests\test_chunker.py tests\test_mcp_server.py tests\test_react_agent.py
```

Do not overwrite the saved retry traces if reproducing; use new filenames. The challenge command is intentionally omitted from this resumed execution record because it is gated on a successful simple run.

### Current readiness and blocker

The Python loop, catalog path, test harness, quote/source validation, and error guards are implemented and the deterministic regression suite passes. The required live Qwen demonstrations remain blocked by structured action-planning failures on the simple query; no live challenge success is claimed. Per the bounded-retry instruction, stop tuning Qwen3:4b here. A next attempt should consider the user's separately authorized model-change decision rather than running more prompt variants against this model. Part D is not ready for successful report/video demonstration.

## Part D repair and live verification (2026-12-02)

- The first model response now contains a short list of visitor information needs and the first tool. Python assigns need IDs. Later structured decisions use separate tool and final shapes, and the CLI uses planning mode by default.
- Planning uses direct reads and section search, with a catalog derived from the source files. The final retry requires an attempt on each planned topic before offering a final decision within the remaining iteration budget. Quotation validation keeps each search result bound to its actual source document and permits partially documented needs.
- Initial Sunday run: three MCP actions reached the correct schedule, but the model planned three navigation steps for a single question and the validator rejected the draft (379.14 s). One focused revision produced a successful Sunday run: one model-selected `get_document(name="hours_access.txt")`, then 9:00 AM supported by `Sunday: 9:00 to 17:00` (124.51 s, two decisions). This run preceded the challenge-specific coverage guard.
- First challenge run: the LLM stopped after an hours-file read and claimed outdoor seating from the schedule (132.36 s).
- Bounded challenge retry: three sequential model-selected MCP actions read the hours file, searched the food menu, and searched dietary notes. The fourth decision returned a final answer (345.43 s). Menu examples and portions of the allergy answer were factual, but several details lacked support from the excerpt attached to their claim. The animal policy was never retrieved. The schedule did not support outdoor seating, the answer omitted uncertainty about the cat policy, and wheat and the kitchen-wide trace warning were missing. The output failed manual grounding verification. Quotation match verifies provenance, while semantic support still requires review.
- The JSON traces and terminal logs use distinct filenames ending in `_fixed` and `_fixed_retry`. The direct retrieval path passed the simple live gate, and the compound demonstration remains incomplete.

From the project root, with local Ollama running, an existing E5-backed Chroma index, and the E5 cache populated:

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:RAG_EMBEDDING_BACKEND = 'e5'
.\.venv\Scripts\python.exe -u -m agent.main 'What time does the cafe open on Sunday?' --model qwen3:4b --max-steps 4 --trace evidence/d_trace_simple_reproduce.json
.\.venv\Scripts\python.exe -u -m agent.main --model qwen3:4b --max-steps 8 --trace evidence/d_trace_challenge_reproduce.json
```

Regression verification on the final code: 37 passed in 500.80 s (chunking, MCP, and ReAct), using cached E5 and an isolated Chroma test directory. Full output: evidence/part_d_pytest_fixed_final.txt.

## Final Part D model experiment: Qwen3:8b (2026-12-02)

The repaired planning implementation and prompts were unchanged. The external evidence harness and watchdog were used only for this evaluation. The same local café index and cached E5 were configured. The machine reported 15.44 GiB usable RAM, 4.42 GiB available before the download, and 150.94 GiB free disk. The 4B runner was already unloaded; the weights remained installed. The official registry blob resumed via HTTP after Ollama's multipart download stalled, its SHA-256 matched the official manifest, and Ollama registered the exact tag. The local inventory records 5,225,388,164 bytes on disk, Q4_K_M, and completion, tools and thinking capabilities. Ollama reported 5.9 GB resident, 100% CPU, zero VRAM and 4096 context. Requests used temperature 0.1, think=false, num_gpu=0, num_predict=1050, one loaded model and one parallel request. The CLI was run with PYTHONIOENCODING=utf-8 and an eight-decision limit. Each live attempt had a 1200-second watchdog and a sustained-low-memory guard.

The structured-action probe passed. It returned a valid one-item plan and a get_document request with name map.txt for a fictional example. Ollama recorded 42 prompt tokens, 52 generated tokens, 8.47 s generation and 21.12 s total, including load. The probe ran separately from the challenge and never called the café MCP server.

| Challenge | Wall time | Decisions returned | MCP actions | Prompt / generated tokens | Generation speed | Stop and assessment |
|---|---:|---:|---:|---:|---:|---|
| 4B, final repaired retry | 345.43 s | 4 | 3 | 6,125 / 738 | 4.15 tok/s aggregate | Final answer returned. It cited the public hours schedule for outdoor seating, missed the cat-policy distinction, and had partial food and allergy coverage. Manual grounding failed. |
| 8B, attempt 1 | 60.30 s | 0 | 0 | Unavailable | Unavailable | The first LLM request was in flight when the watchdog interrupted it after four consecutive low-RAM samples. The lowest sampled available RAM was about 128 MiB. Page reads reached about 662/s and pages input about 12,240/s during monitoring. |
| 8B, permitted cold-start retry | 76.72 s | 1 | 1 submitted and returned to the logger | 669 / 62 | 5.46 tok/s for the completed decision only | The evidence logger crashed with a duplicate kind argument when recording the MCP result. It lost that observation before the ReAct loop received it. There was no second model decision or final answer. |

Unloading the runner after the first attempt restored 6.76 GiB available, enabling the permitted mechanical retry with E5 starting first. On the retry, the lowest available sample was 390 MiB from Windows paging counters (398 MiB in the separate 15-second memory journal). Pages Input/sec reached approximately 54,883 during cold load. No applications were closed. Peak paging includes model loading and file-backed reads, so it is not treated as a direct measure of pagefile-only traffic.

The one observed 8B challenge action was valid structured output. It independently selected search_sections with query "Can I sit outside?", top_k=3 and category="visiting". The plan listed seating, food and allergies but omitted the cat constraint, as did the selected query. The action was journaled before dispatch. The traceback shows execution returned an observation to the wrapper, but the result text/status was not persisted, so retrieval coverage, quotations, citations and final factual correctness cannot be measured for 8B. The logger failure occurred because both the journal event and the returned Observation used the key kind. There is no complete 8B trace or answer. The 8B speed above is for a short action and cannot establish end-to-end superiority over 4B.

The FAQ confirms a small terrace where dogs are allowed and says assistance animals are welcome anywhere. It does not explicitly cover ordinary pet cats. The food menu and allergy notes remain the ground truth for food examples, ingredients, shared surfaces and the warning to notify staff. No generated 8B claim was available to check against those sources. Factual accuracy and the three sequential tool-action requirement were therefore not demonstrated by 8B. The conditional 8B Sunday run was not triggered. The existing 4B Sunday run and the 4B multi-step trace remain the usable evidence with the previously documented challenge limitations.

See the separate part_d_8b_* evidence files for the model inventory, probe, append-only journals, terminal output, watchdog status, RAM samples and paging counters. The exact harness used is archived as part_d_8b_harness_as_run.py. This concludes the final model experiment. Part D can be submitted with the implemented agent, successful 4B Sunday stopping case, genuine 4B multi-step trace and documented limitations. The complex challenge has no successful grounded demonstration.


## Additional authorized 8B retry after the logger fix

The external logger now stores the MCP observation under its own key. The Part D source, prompts, E5 index, model settings, and watchdog were unchanged. This cold-start run was the one additional attempt authorized after the earlier logger failure.

- The run completed seven LLM decisions in 838.65 seconds inside the agent, or 848.75 seconds end to end under the watchdog. It stopped at the agent's 13,000-character history budget with stop reason context_limit. The 20-minute watchdog and memory guard did not intervene.
- All three sequential MCP actions succeeded. Iteration 1 searched Can I sit outside? (top_k=3, visiting) and returned work-seating, reservations, and children sections. It omitted the cat constraint and missed the ANIMALS section. Iteration 2 searched food options (top_k=3, menu) and found all-day plates, sandwiches, and a drinks section. Iteration 3 searched allergy considerations (top_k=3, dietary) and found nuts, eggs, and the instruction to tell staff, while missing dairy, wheat, and the kitchen-wide trace warning.
- Iterations 4 through 7 produced the same rejected final draft. It combined egg, sandwich and drink snippets into one purported menu_food.txt excerpt. The drink came from menu_drinks.txt and the combined excerpt did not exist in a single observation. The work-policy quote did not support outdoor seating or any permission for a cat. The nut-trace quote was authentic and supported the shared pastry surface and trace caution. The instruction to tell staff was retrieved separately, so that clause needed its own quote. The draft omitted the cat-policy uncertainty and did not cover the full allergy guidance.
- Ollama counted 14,701 prompt tokens and 1,165 generated tokens across the seven decisions. Aggregate generation was 2.57 tokens/s over 454.02 seconds of generation. The 4B challenge retry took 345.43 seconds, generated 738 tokens at 4.15 tokens/s, and returned a factually defective final answer. The 8B run had more decisions and a longer history, so these timings describe the observed runs rather than an isolated hardware benchmark.
- Starting available RAM was 7.81 GiB, and the lowest sampled available RAM was 1.34 GiB. Ollama reported a 5.95 GB CPU runner with zero VRAM and 4096 context. Windows page-input counters peaked during the run at about 83,679 pages/s and page reads at 686/s. Those counters include file-backed model reads. No user applications were closed, and the model runner was unloaded after the attempt.

The complete JSON trace, terminal capture, separate event journal and resource samples are archived under d_trace_8b_logger_retry.json and part_d_8b_logger_retry_*. This attempt confirms genuine multistep execution and quote rejection, but produced no accepted grounded answer. The conditional 8B Sunday check was not triggered. Part D is suitable for submission with the existing successful 4B Sunday run and the documented challenge limitation.


## Part D bounded final corrections (2026-12-02)

### Changes

- `src/agent/react_agent.py` hashes rejected claim drafts with whitespace normalized. An identical rejected claim set ends correction immediately. A distinct draft gets at most two corrections in total. The fallback renders only claims in the last draft that passed per-claim validation and lists every other planned need under “Could not be verified from the documents.” Each new rejection replaces the preceding draft/feedback pair in the model history. All decisions remain in the trace, tool observations are retained, and the 13,000-character cap remains in force.
- The validator reports the claim index, need ID, failed excerpt number or source, and the corrective action. Each claim cites one source and can quote up to four independent contiguous excerpts from it. Claims spanning multiple sources should be split. The live schema requests the `excerpts` array. The parser and renderer still accept the legacy single `excerpt` string, so existing scripted decisions remain compatible.
- The planning prompt now tells the model to preserve qualifiers in needs and search queries and compare needs with the catalog headings before searching. It contains no challenge-specific routing, filenames or answers.
- `tests/test_react_agent.py` adds ScriptedLLM tests over real stdio MCP for duplicate rejection, the two-correction cap, constant-sized replacement history, actionable feedback and independent excerpts. A fabricated second quote invalidates only its claim while a separately verified claim survives fallback.

### Test run

The full suite collected 48 tests in an isolated TEMP database. **46 passed, 2 failed, 2 warnings in 462.16 s.** All ReAct tests passed. The two failures were older indexer tests (`test_index_documents` and `test_the_id_is_the_file_name`) that reached cleanup, where Windows raised WinError 32 for a Chroma index file still held open. The warnings were caused by a pytest cache write permission error. To honor the no-download constraint, the pytest parent used cached E5 in place of Chroma's uncached default MiniLM for tests that instantiate the default embedding function. The suite and live index were otherwise untouched. See `evidence/part_d_pytest_final_loopfix.txt`.

### Bounded live runs

Both runs used local qwen3:4b, CPU inference, 4096 context, temperature 0.1, thinking disabled and the cached E5 configuration. Windows reported 8.706 GiB available before the challenge, below the 9 GiB threshold for 8B.

| Run | End-to-end wall time | LLM decisions / MCP calls | Ollama prompt / generated tokens | Generation | Stop and assessment |
|---|---:|---:|---:|---:|---|
| Sunday | 97.77 s | 2 / 1 | 1,806 / 132 | 5.83 tok/s aggregate | final_answer. Pass. The observed public schedule says Sunday 9:00 to 17:00 and confirms the answer. |
| Challenge | 688.00 s | 6 / 3 | 12,535 / 1,608 | 3.41 tok/s aggregate | final_answer. Fail on manual review. Three successful MCP actions, two rejected drafts, and a final whose quotes passed provenance validation. |

The challenge retrieved the public hours document, all-day plates and sandwiches, and the full allergens document. The first draft was rejected for an invalid menu excerpt and an invalid allergy excerpt. The next fixed the allergy excerpt but failed the menu check again. On the second correction, the final passed exact matching. Its first confirmed item was the question itself coupled with the hours schedule, which is not evidence for outdoor seating. The menu quotes identify food options, and the allergy quote supports telling the register before ordering. The answer omits the other allergy details present in the retrieved document.

### Challenge manual checklist

| Item | Result | Evidence |
|---|---|---|
| (a) Retrieved the animal/terrace passage in faq.txt | **Fail** | No tool observation included the ANIMALS section. |
| (b) No unsupported claim about cats | **Pass (narrowly)** | The new final repeated the question about the cat and asserted no permission or ban. It still failed to answer or explicitly mark the cat policy unverified. The source allows dogs on the small terrace and assistance animals anywhere, and does not mention ordinary cats. |
| (c) Every confirmed item is supported by its passage | **Fail** | The hours excerpt is authentic but says nothing about outdoor seating or pets. The actual menu quotes and staff-notification quote are relevant to their respective topics. |
| (d) Missing items are listed as not found | **Fail** | It gave “NOT DOCUMENTED: nothing reported,” despite unresolved outdoor seating and ordinary cat policy. |

**Quote matching proves provenance, not that the quote supports the claim.** The deterministic retry safeguards passed their regression tests. The challenge's final_answer status does not establish factual success. The only live runs were the scheduled Sunday and challenge runs. Captures and JSON traces are `part_d_simple_final.txt`, `d_trace_simple_final.json`, `part_d_challenge_final.txt`, and `d_trace_challenge_final.json`, under evidence.
