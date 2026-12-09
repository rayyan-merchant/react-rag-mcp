# Part A — retrieval pipeline and chunking evaluation

## Scope and implementation

This records Part A only. The assignment requirements were read in `assignment-03.pdf`; no Part B, C, or D experiments were run. The implementation reads the seven source text files in `data/documents/`, embeds them with the real `intfloat/multilingual-e5-small` Sentence Transformers model (384 dimensions), stores vectors, text and source/section metadata in ChromaDB, embeds queries with the E5 `query: ` prefix, and retrieves by cosine distance. Document text uses E5's `passage: ` prefix. The walkthrough's baseline is in-memory, whole-file retrieval; the evaluation compares this with persistent section-based chunks.

The source documents yielded 7 baseline documents and 35 section chunks. `steps/01_chromadb.py` independently computes cosine distance for its oat-milk example; its result (0.194215) matches ChromaDB's returned distance (0.194215). The Chroma collections use cosine space (`hnsw:space=cosine`; the embedding function's default is also cosine). Smaller distance means closer vectors.

## Walkthrough questions and manual relevance review

All six questions and their gold labels are in the walkthrough output. Every top-1 retrieved source is the labeled source. I checked the retrieved source content against the question; relevance here is about whether the content actually supports the answer, not merely whether the file label matched.

| Question | Top-1 source (distance) | Manual content assessment |
|---|---|---|
| What time do you close on Friday? | `hours_access.txt` (0.199) | Relevant. The retrieved file states Friday closes at 22:00 and last orders are 15 minutes before locking. The whole-file result also contains unrelated directions and parking sections. |
| Can I bring my dog? | `faq.txt` (0.217) | Relevant. The ANIMALS section says dogs are welcome on the terrace and not inside. Whole-file retrieval also includes unrelated work, Wi-Fi, and payment information. |
| Do you have oat milk? | `allergens.txt` (0.194) | Relevant. WITHOUT MILK identifies oat milk as an available substitute. Other allergen sections are also present because the baseline returns the entire file. |
| How much is a flat white? | `menu_drinks.txt` (0.218) | Relevant. ESPRESSO BAR gives the flat white price ($4.00). The whole-file result includes other drinks and preparation notes. |
| Is there anything vegan to eat? | `allergens.txt` (0.180) | Relevant. WITHOUT ANIMAL PRODUCTS identifies vegan food options. Other dietary sections are included as irrelevant extra context. |
| What is the wifi password? | `faq.txt` (0.223) | Relevant. IS THERE WIRELESS INTERNET? explains the guest network and that its password is printed on the coaster and changes monthly; it does not expose a fixed password. |

Full retrieved top-1 document text and the top-three ranks/distances are saved in `part_a_retrieved_content_review.txt`. The file-level labels are all correct for these six questions, but they do not by themselves establish that every returned passage is useful; the manual review above supplies that check.

## Semantic versus keyword search

The walkthrough's two original comparisons are saved in `part_a_a1_rag_pipeline_walkthrough.txt`. For both, the naive keyword and E5 vector searches happened to rank the same correct file first. The pet query shares the word “pet”; the warm-drink query shares generic overlaps. Those examples alone do not demonstrate an advantage for semantic search.

A supplemental controlled example is saved in `part_a_semantic_keyword_comparison.txt`: “What is a comforting beverage for a deep freeze?” The naive keyword counter found zero matches in every file and selected `allergens.txt` by stable file order, while E5 ranked `menu_drinks.txt` first at cosine distance 0.171. That document describes thick drinking chocolate as popular when the temperature drops below ten degrees. The query's content words (comforting, beverage, deep, freeze) do not appear in the returned text. This demonstrates useful paraphrase matching for this example. The keyword baseline is intentionally simple, with an incomplete stop-word list and a zero-score tie resolved by file order; this is not a broad benchmark of lexical retrieval.

## Section chunking experiment

The 15 hand-labeled evaluation questions were checked against the source sections. All source-file and section labels correspond to the actual documents. Metrics below are the actual output of `a2_improvement_eval.py` after correcting the baseline focus numerator so that repeated chunk titles are not counted repeatedly as text in a single whole-file document.

| Configuration | File hit@k | Section hit@k | MRR | Mean context chars | Focus share |
|---|---:|---:|---:|---:|---:|
| Whole files, k=1 | 86.7% | n/a | 0.87 | 1,469 | 18.7% |
| Whole files, k=3 | 100.0% | n/a | 0.93 | 4,368 | 7.5% |
| Sections, k=1 | 100.0% | 100.0% | 1.00 | 369 | 86.1% |
| Sections, k=3 | 100.0% | 100.0% | 1.00 | 1,044 | 30.4% |

All 15 section-based k=3 top results match both the gold file and exact gold section. At k=1, file hit rises from 13/15 to 15/15, MRR from 0.87 to 1.00, and mean context falls by 74.9% (1,469 to 369 characters). At k=3, section chunking retains all exact matches and mean context falls by 76.1% (4,368 to 1,044 characters). Focus share also improves in both comparisons. The section k=3 context includes additional ranked chunks, so its focus share is lower than section k=1; it still exceeds the whole-file k=3 baseline.

Metric definitions in the implementation: hit@k is the fraction of questions whose gold file occurs in the top k; section hit@k checks the exact `(source, section)` pair; MRR is the mean reciprocal rank of the gold file; context characters sum retrieved document text after stripping the E5 passage prefix; focus share is gold-section characters divided by retrieved context characters. The corrected numerator removes the repeated file title from each section chunk's gold length because the baseline whole file contains that title once. This correction changes only the evaluation calculation, not retrieval or labels.

## Part A requirement coverage

1. **Vector database and semantic retrieval:** demonstrated by `steps/01_chromadb.py`, using real E5 vectors and ChromaDB cosine search.
2. **Pipeline stages:** the walkthrough explains loading, embedding, storing, and top-k query search, including E5 query/passage prefixes and source metadata.
3. **At least five retrieval questions:** six are run, with gold labels, top-three distances, and manual top-1 relevance review above.
4. **Keyword versus semantic retrieval:** the provided comparison is run and analyzed honestly, including its inconclusive original pairs and the saved supplemental paraphrase case.
5. **One retrieval improvement and comparison:** section-based chunking is evaluated against whole-file retrieval in all four configurations (two k values per representation), with hit, exact section hit, MRR, context size, and focus reported.

## Limitations and interpretation

This is a small seven-document corpus and a 15-question hand-labeled set, so perfect section results should not be generalized to larger or more varied corpora. The focus share depends on the chosen gold-section lengths, and the keyword comparator is a minimal word-overlap baseline. The walkthrough collection is in-memory; the chunking evaluation uses the assignment's persistent Chroma collections. E5 is a local real model, not a mock/hash embedding. This phase verifies the Part A retrieval work only; no full Parts B, C, or D experiments were executed.

## Reproduction commands

Run from the assignment project root in PowerShell, with the existing `.venv` and locally cached E5 model. The offline variable ensures the experiment uses the cache and does not request a cloud service.

```powershell
$env:HF_HOME = Join-Path $PWD '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:RAG_EMBEDDING_BACKEND = 'e5'
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe steps\01_chromadb.py 2>&1 | Tee-Object evidence\part_a_step01_chromadb.txt
.\.venv\Scripts\python.exe assignment\part_a\a1_rag_pipeline_walkthrough.py 2>&1 | Tee-Object evidence\part_a_a1_rag_pipeline_walkthrough.txt
.\.venv\Scripts\python.exe assignment\part_a\a2_improvement_eval.py 2>&1 | Tee-Object evidence\part_a_a2_improvement_eval.txt
```

The commands above reproduce the three primary experiments. `part_a_retrieved_content_review.txt` contains the separately captured top-1 document review, and `part_a_semantic_keyword_comparison.txt` contains the supplemental E5-versus-keyword query, ranking, word-overlap audit, and retrieved evidence excerpt. Setup/environment verification from the prior phase remains in `setup_verification.txt` and `setup_commands.md`.
