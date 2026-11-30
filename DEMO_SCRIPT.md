# Demo video script (screen recording, target 12–15 min)

The assignment requires you to *explain* each point, in your own voice. This is a shot list with the
talking points; record after `bash assignment/run_all.sh` has run once so the model is warm.
Say what you would say in an oral exam: what does it do, and **why**.

## Part A (≈4 min)
1. Terminal: `uv run python assignment/part_a/a1_rag_pipeline_walkthrough.py`. Pause on each stage.
   - [1] LOAD: 7 files. [2] EMBED: 384-dim vector – "the model maps meaning to a point in space".
   - [3] STORE: ChromaDB holds id + text + vector + metadata. [4] SEARCH: question embedded the *same* way, nearest vectors returned.
2. Six test questions (point 3): for each, read the retrieved file, say relevant / partly / not, and why.
3. Stage [6]: semantic vs keyword. Show the keyword result, then the vector result, then the "words that literally appear" line.
4. Explain top-K (K=3: how many neighbours are returned; too small misses, too large floods the LLM).
5. `uv run python assignment/part_a/a2_improvement_eval.py`: explain the hypothesis, read the table honestly
   (including any question the improvement gets wrong), and the ctx-chars column.

## Part B (≈3 min)
1. `steps/02_mcp_raw.py` then `assignment/part_b/b1_…py`: point at `initialize` → response → `notifications/initialized` (no id) → `tools/list` → `tools/call`.
2. Say: `tools/list` = discovery (names + JSON-Schema), `tools/call` = invocation. Show the `isError` failure case.
3. `b2_…py`: name the server (`src/server/main.py`), the client (`ClientSession`), and two tools.
4. One sentence you must say clearly: **MCP standardises how a client discovers and invokes a tool; it does not search anything. The search is ChromaDB inside the tool.**

## Part C (≈3 min)
1. `c1_rag_llm_demo.py --prompt basic`: narrate the five stages for 2–3 questions (don't skip any of the five).
2. The not-in-documents questions: say honestly whether it admitted ignorance or invented something.
3. If it invented: `--prompt strict`, show NOT_IN_DOCUMENTS, and name the application-level safeguards.

## Part D (≈5 min)
1. Open `src/agent/react_agent.py`: show the loop; mark **reason** (LLM call), **act** (`toolbox.execute`), **observe** (`messages.append` of the tool result).
2. Run the challenge request: `uv run python -m agent.main`. Narrate ≥ 3 iterations (tool, arguments, result, why the next decision).
3. Show the two cases required: a multi-call task (challenge) and a stop-and-answer (`agent.main "What time does the cafe open on Sunday?"`).
4. Show the safeguards: run `pytest tests/test_react_agent.py -v`; name invalid tool, bad arguments, tool error, repeat, max steps.
5. One-shot vs ReAct: one-shot = decide once, call once, answer; ReAct = observation changes the next decision (e.g. cats not found in the animals section → decide what else is missing).
6. State **one limitation** and your fix (e.g. small-model tool selection → larger model / few-shot examples; context growth → truncate or summarise old observations).
