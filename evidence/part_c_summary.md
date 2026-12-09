# Part C — Connect the LLM and RAG

## Scope and result

Part C remains a one-shot RAG baseline. The experiments use local Ollama `qwen3:4b` (Q4_K_M), real cached `intfloat/multilingual-e5-small` embeddings, the existing ChromaDB collections, and MCP stdio tools. No cloud inference, mock embeddings, assignment-data changes, or Part D loop were used. The five-stage path is: (1) user question; (2) Qwen native tool decision; (3) `tools/call` over MCP, or a separately labeled application fallback if no tool was selected; (4) E5 embeds the query and ChromaDB retrieves actual café passages; (5) Qwen generates an answer from that context and the application validates structured fields/citations in the strict version.

The baseline is **not fully reliable**. On the full seven-question runs, the basic prompt requested a tool for only one answerable question; the structured strict full run had useful concise answers for the hours and directions questions and correctly abstained for both out-of-scope questions, but failed to answer other in-scope questions. Later safeguards and focused rechecks improved retrieval coverage and prevented incomplete outputs from being presented as answers, but did not eliminate selection or generation failures. This is acceptable evidence for the educational baseline and motivates Part D.

## Runtime and retrieval setup

- Ollama: local `qwen3:4b`, CPU-only (`ollama ps` showed `100% CPU`, context 4096, runner `llamacpp`; loaded size about 3.2 GB).
- Request configuration: `num_gpu=0`, `num_ctx=4096`, temperature `0.1`; one parallel request and one concurrently loaded model via launcher environment. Decision/answer requests use explicit generation limits and a 900-second client timeout. `think:false` is requested for answer generation, but it did not suppress reasoning-like text in the free-text experiment.
- E5 is real `intfloat/multilingual-e5-small`; retrieval uses existing `sections` collection (35 chunks; `documents` has 7 documents). Both persisted collections use cosine distance. No max-distance cutoff is active.
- Ollama was run sequentially. RAM available before the larger experiment was about 5.39 GiB; during loaded inference observations were roughly 1.3–2.6 GiB available. The model loaded size was ~3.2 GB. This fits 16 GB, but leaves reduced headroom while the model is resident. No applications were terminated.

## Source and indexed-data correction

The source `menu_drinks.txt` and indexed `menu_drinks.txt` passage say **Flat White $4.00** and **Cafe Latte $4.20**. Corrected the erroneous flat-white $4.20 statement in `evidence/part_a_summary.md`; no Part A experiments were repeated. The almond croissant source passage says $3.20.

## Experiments and observed outcomes

Raw output files are preserved separately by run/version; later experiments do not overwrite earlier failed evidence. The question-level classifications below are manual comparisons with the retrieved passages and original café documents.

| Question | Basic run (basic prompt, 7 questions) | Structured strict full run (7 questions) | Later strict rechecks / factual assessment |
|---|---|---|---|
| Wednesday/Sunday hours | LLM selected `search_sections` (`opening hours`); successful retrieval; correct factual answer, but reasoning-like text leaked and no citation in basic prompt. | LLM selected `search_sections`; retrieved `hours_access.txt`; concise correct answer: closed Wednesday, opens Sunday 9:00; citation file was retrieved. | Correct and grounded. |
| Latte and almond croissant prices | No LLM tool call; blank answer. Tool-selection failure, no retrieval or useful generation. | LLM requested two calls, but one-shot executed only the first (latte). The answer correctly abstained because croissant evidence was absent from that first result. | Final guard recheck: no LLM call; app fallback retrieved both `Cafe Latte $4.20` and `Almond croissant $3.20` in 8 passages. Qwen still returned empty JSON fields; application rejected it as incomplete. This is a generation failure after successful fallback retrieval. Do not mistake valid retrieved facts for a successful answer. The two-call/first-call-only behavior remains a Part D motivation. |
| Dairy-free options | No LLM tool call; blank answer. | No LLM tool call; strict app returned unavailable. | Targeted runs: one model-selected query used the wrong menu category and was corrected by removing the optional filter; a later no-call fallback retrieved dietary passages. The details-schema response listed dairy-free examples, grounded in `allergens.txt`, but soup wording is an inference from “plant-based most days,” so must retain its stated caveat. A subsequent empty structured response was safely rejected. Selection and answer completeness remain inconsistent. |
| Directions from Kitasawa station | No LLM tool call; blank answer. | LLM selected `search_sections`; retrieved `GETTING HERE` and `WHERE WE ARE`; correct route (south exit, toward river, right at second light) with retrieved-file citation. | Correct and grounded. |
| Wi-Fi and laptop charging | No LLM tool call; blank answer. | No LLM tool call; strict app returned unavailable. | Rechecks: earlier model-selected query/category and fallback retrievals found Wi-Fi but not the separate `POWER OUTLETS` facts. Final retrieval-guard recheck found Wi-Fi passage but not outlets; model returned empty schema and the guard reported incomplete. Retrieval coverage is incomplete for the compound question; the application did not present a false complete answer. |
| Alcohol/cocktails | No LLM tool call; blank, not a meaningful abstention. | LLM searched menu; retrieved actual drink menu; structured `NOT_IN_DOCUMENTS`; app gave unavailable response. Correct abstention because documents do not establish alcohol service. | Correct abstention; the collection cannot establish a negative policy with certainty, so response is properly scoped as “not found in documents.” |
| Gift cards | No LLM tool call; blank, not a meaningful abstention. | LLM selected a search; payment/takeaway passages retrieved; structured `NOT_IN_DOCUMENTS`; app gave unavailable response. | Correct document-grounded abstention. |

### Run-level counts

- **Basic full run:** LLM tool decision on 1/7 questions and 1/5 answerable questions; that call succeeded and yielded one factually correct answer. Four other answerable questions and both out-of-scope questions had no tool call and blank output. Therefore 0/2 useful abstentions for out-of-scope in this run. This is a tool-selection failure, not a retrieval failure.
- **Structured strict full run:** LLM requested a tool on 5/7; all five MCP calls executed successfully. One two-call decision was reduced to the first call by the one-shot application. Two of five answerable questions received correct, concise answers; the compound price question conservatively abstained because the pastry had not been retrieved. Two of two out-of-scope questions returned the unavailable response after actual retrieval. The remaining three answerable questions either had no model-selected tool call and were conservatively blocked by the then-current strict guard, or had incomplete evidence/answer; these are not counted as correct answers.
- **Focused later rechecks are diagnostic, not replacements for the full-run score.** They show category-filter removal and broad fallback can improve evidence retrieval, but a valid citation does not prove that all answer clauses are covered. Empty structured fields are classified as generation/completeness failures; absent or irrelevant passages are retrieval failures; no model call is a tool-selection failure; application fallback is never counted as an LLM-selected call.

### Basic versus strict behavior and safeguards

The initial free-text strict run (`part_c_strict_initial.txt`) exposed reasoning-like output, token truncation, and a sentinel check that could mistake sentinel text inside reasoning for the actual answer. The structured-output full run (`part_c_strict.txt`) used Ollama JSON Schema output and produced concise answer fields, but native tool selection remained unreliable and answer completeness varied. Subsequent focused rechecks tested generic fallback retrieval and required supporting-fact details. The final fallback recheck retrieved both price facts but the model emitted empty fields; the application guard correctly declined to show a fabricated or incomplete answer.

Strict safeguards now: use structured output for the answer; require concrete supporting details; accept citations only when their file names occur in the retrieved context; handle `NOT_IN_DOCUMENTS` as a structured field; reject empty/incomplete answer fields; and use a generic fallback search only when the model made no tool call. Retrieval adaptations remove an optional category filter and broaden top-k for that generic fallback. These are application-triggered calls and are logged distinctly from model decisions. Safeguards reduce unsupported output, but do not guarantee answer coverage or correctness. A valid citation alone is not factual verification; supporting statements were manually checked against the actual retrieved text above.

Thinking mode caveat: `think:false` did not prevent reasoning-like text in the initial free-text response. Structured format kept displayed answer fields concise in later runs, but it did not fix selection or completeness. No query-specific answers or tool choices are hardcoded. Part C still executes only one selected MCP call; it does not repeat selection based on the first result and does not implement Part D's iterative loop.

## Threshold calibration

`calibrate_threshold.py` ran against real E5 and the existing source chunks, with E5 query/passage prefixes and the same cosine metric as ChromaDB. The 15 in-scope and 10 out-of-scope labels were checked against the café source documents. Best-hit distances:

| Group | Minimum | Median | Maximum |
|---|---:|---:|---:|
| In-scope | 0.086 | 0.153 | 0.223 |
| Out-of-scope | 0.166 | 0.188 | 0.261 |

The ranges overlap (`0.223 >= 0.166`). A single cutoff would reject some real questions or accept unanswerable ones; no arbitrary distance threshold was enabled. Retrieval distance alone is not an answerability classifier.

## Reproduction commands

Run from the project root in PowerShell, with the existing Ollama server running and cached E5 available:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:RAG_EMBEDDING_BACKEND = 'e5'
$env:OLLAMA_MODEL = 'qwen3:4b'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
.\.venv\Scripts\python.exe -u steps\04_rag.py 2>&1 | Tee-Object evidence\part_c_step04_rag.txt
.\.venv\Scripts\python.exe -u assignment\part_c\c1_rag_llm_demo.py --prompt basic 2>&1 | Tee-Object evidence\part_c_basic.txt
.\.venv\Scripts\python.exe -u assignment\part_c\c1_rag_llm_demo.py --prompt strict 2>&1 | Tee-Object evidence\part_c_strict.txt
.\.venv\Scripts\python.exe -u assignment\part_c\calibrate_threshold.py 2>&1 | Tee-Object evidence\part_c_threshold.txt
ollama ps
```

The preserved `part_c_strict.txt` is the original complete seven-question structured strict version; focused later versions are in their explicitly named `part_c_*rechecks.txt` files. Re-running the commands above with the current source may replace the named capture, so archive/copy it first when reproducing if prior evidence must remain unchanged. Basic/strict scripts execute their built-in question sets. Calibration is deterministic relative to the local collection/model versions but measured values may vary with dependency/model versions.

## Evidence inventory

- Starter execution: `evidence/part_c_step04_rag.txt`, `evidence/part_c_step04_elapsed.txt` (189.9 s).
- Basic full run: `evidence/part_c_basic.txt`, `evidence/part_c_basic_elapsed.txt` (645.3 s).
- Strict free-text run: `evidence/part_c_strict_initial.txt`, `evidence/part_c_strict_initial_elapsed.txt` (782.6 s).
- Structured strict full run: `evidence/part_c_strict.txt`, `evidence/part_c_strict_elapsed.txt` (5481.2 s; ~91.4 minutes; CPU inference).
- Threshold: `evidence/part_c_threshold.txt`; collection/model/metric checks: `evidence/part_c_environment_checks.txt`.
- Preserved intermediate and targeted outputs: `part_c_toolchoice_probe*.txt`, `part_c_structured_output_probe.txt`, `part_c_safeguard_rechecks.txt`, `part_c_strict_completeness_rechecks.txt`, `part_c_structured_details_rechecks.txt`, `part_c_facilities_final_recheck.txt`, and `part_c_final_retrieval_rechecks.txt` under `evidence/`.
- Part A/B evidence remains present; corrected summary: `evidence/part_a_summary.md`.

## Source changes in this phase

- `steps/04_rag.py`: use `sys.executable` for the MCP subprocess instead of relying on `uv`; configure existing local Qwen, CPU/context/temperature/token budget and long request timeout; print tool errors and retrieved context for evidence.
- `assignment/part_c/c1_rag_llm_demo.py`: log selected versus fallback calls and retrieved passages; preserve one-shot first-call behavior; add generic strict fallback for no-call cases, remove optional category restriction and broaden fallback retrieval, request structured answer/details/citations, validate citation membership and incomplete fields, and safely handle the missing-information sentinel. No answer or tool choice is keyed to a test question.
- `src/agent/llm.py`: add optional Ollama response-format/schema argument so the strict path can request JSON Schema output while retaining native tool selection.
- `evidence/part_a_summary.md`: correct the source-verified flat-white price to $4.00 (Cafe Latte remains $4.20).

No dependencies were added or upgraded. No assignment source data or Part D files were changed.

## Requirement coverage (original PDF points 12–15)

12. **Run LLM-enabled RAG example:** completed `steps/04_rag.py`; local Qwen selected `search_sections` for the dog-access question, actual FAQ text was retrieved, and the answer was correct; raw output and elapsed time saved.

13. **Ask at least five café questions in demonstration:** the basic and structured strict full runs each execute all five answerable questions, and also both out-of-scope questions. The results table provides the actual outcomes; several are failures/incomplete and must be shown honestly in the video.

14. **Describe sequence:** user question → Qwen native tool decision → MCP invocation (or explicitly labeled no-call fallback) → real E5/Chroma context → structured/free-text answer and application validation. The runs log each stage and actual passages.

15. **Test unavailable information:** alcohol/cocktails and gift cards are absent from source documents. The structured strict run retrieved related real passages and returned `NOT_IN_DOCUMENTS`, which the application converted into an appropriately scoped abstention. Threshold ranges overlap, so distance alone cannot safely determine answerability.

## Demonstration guidance and readiness

For a concise video, show the successful starter dog question, then hours and directions from the structured strict evidence, one out-of-scope abstention, and the compound latte/croissant case. Explain that the one-shot run executes at most the first requested call and that later fallback/rechecks still produced an incomplete generation even after retrieving both prices. This makes a concrete transition to Part D without implementing it in Part C.

Part C is ready to report and demonstrate as an honest baseline with clear limitations. The model is locally runnable; answer quality is inconsistent and CPU runs are slow (the seven-question structured strict run took about 91 minutes). No Part D work has started.
