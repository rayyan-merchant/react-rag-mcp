# Wandering Kettle | Local Qwen and GPT-6.2 Sol results

Use this addendum alongside the original assignment report and the phase summaries. Parts A and B were previously verified and were not rerun. This comparison uses saved local results and new hosted runs against the same café documents and local E5/ChromaDB retrieval tools.

## Part C | One-shot RAG

| Case | GPT-6.2 Sol result |
|---|---|
| Wednesday and Sunday hours | Correct. Closed Wednesday, opens Sunday at 9 AM. |
| Latte and almond croissant | Correct. $4.20 and $3.20, $7.40 at listed prices. Both passages appeared in the one MCP response after the existing strict application guard broadened the query. |
| Dairy-free options | Correct. Grounded examples and shared-equipment warning from the dietary notes. |
| Directions from Kitasawa station | Correct. The south exit, route, approximate walk and café entrance match the public directions. |
| Wi-Fi and charging | Partial. Correct Wi-Fi details. Retrieval missed POWER OUTLETS in faq.txt, so the model appropriately limited its answer to the passages it received. |
| Alcohol or cocktails | Correct abstention. |
| Gift cards | Correct abstention. |

Sol selected one native tool in each of seven cases, and all seven MCP calls succeeded. Four of five answerable questions were complete and one was partial. Two of two unavailable questions received appropriate abstentions. The five substantive answers cited retrieved files and the cited passages support the stated facts. The saved Qwen3:4b structured strict run selected tools in five of seven cases, completed two of five answerable cases and abstained correctly on both unavailable cases. That historical run used an earlier guard version, so the scores compare observed configurations rather than isolating model effects. See [local summary](part_c_summary.md) and [Sol output](part_c_sol_strict_responses.txt).

## Part D | Iterative ReAct

| Model and case | Time | Decisions / MCP calls | Input / output tokens | Result |
|---|---:|---:|---:|---|
| Qwen3:4b Sunday | 97.77 s | 2 / 1 | 1,806 / 132 | Correct at 9 AM. |
| GPT-6.2 Sol Sunday | 15.37 s | 2 / 1 | 2,319 / 129 | Correct at 9 AM. |
| Qwen3:4b final challenge | 688.00 s | 6 / 3 | 12,535 / 1,608 | Returned an answer that failed manual grounding. |
| Qwen3:8b logger retry | 838.65 s | 7 / 3 | 14,701 / 1,165 | Stopped at the context cap after rejected drafts. |
| GPT-6.2 Sol challenge | 35.85 s | 4 / 3 | 7,458 / 1,311 | Grounded final answer. |

The challenge made three separate semantic searches and fed each observation into the next decision. The fourth decision returned a final answer. Manual review passed all four checks:

1. The first response contained the FAQ animal passage and the small terrace.
2. The answer correctly separated dog and assistance-animal policy from the undocumented ordinary pet cat policy.
3. The retrieved passages support the confirmed food examples, dairy, wheat, nuts, eggs, shared surfaces, trace warning and instruction to inform the register before ordering.
4. The answer explicitly identified unavailable cat access and cat-related allergy information.

Quote matching checks provenance. Semantic support was checked manually. End-to-end timings include local retrieval and hosted calls as applicable. Token counts are provider-reported and use different tokenizers. Hosted generation speed and RAM were not measured, so no hardware speedup is claimed. See [local summary](part_d_summary.md), [Sunday log](part_d_sol_simple_retry.txt), [Sunday trace](d_trace_sol_simple_retry.json), [challenge log](part_d_sol_challenge.txt) and [challenge trace](d_trace_sol_challenge.json).

## Reproduction

Run from the project root with the existing Python environment and index. Fill in the ignored .env locally. The backend sends the model conversation and retrieved passages to OpenAI. MCP execution, ChromaDB and E5 remain local.

```powershell
$env:RAG_LLM_PROVIDER='openai'
$env:PYTHONIOENCODING='utf-8'
$env:HF_HOME=Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE='1'
$env:RAG_EMBEDDING_BACKEND='e5'
.\.venv\Scripts\python.exe -m assignment.part_c.c1_rag_llm_demo --prompt strict
.\.venv\Scripts\python.exe -m agent.main 'What time does the cafe open on Sunday?' --decision-mode planning --max-steps 8
.\.venv\Scripts\python.exe -m agent.main "I'm planning to visit the café with my cat. Can I sit outside, what food options are available, and are there any allergy considerations I should know about?" --decision-mode planning --max-steps 8
```

To use Ollama again, remove RAG_LLM_PROVIDER from the shell environment. No dependency change was needed. The optional adapter is in src/agent/openai_llm.py, with provider selection in the Part C runner and Part D CLI. Sol uses the Responses API for Part C native function calls and JSON mode with the existing schema included in the prompt for structured decisions. Application validation remains in place. Early HTTP 400 runs are preserved separately. The successful Part C transcript still shows the old Ollama-only settings banner, which was corrected in the source after capture.

## Demonstration

Show the Part C workflow and one abstention, then the Sunday quick stop and the three sequential challenge observations in Part D. The Sol challenge and Sunday cases passed manual review. The local challenge failures remain part of the report and illustrate why iteration and quotation validation alone cannot guarantee a grounded result.
