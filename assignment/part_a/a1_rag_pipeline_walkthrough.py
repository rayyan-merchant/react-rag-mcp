"""
Part A (points 1-4): the RAG retrieval pipeline, stage by stage.

    [1] LOAD    text files are read from data/documents/
    [2] EMBED   the embedding model turns each text into a 384-number vector
    [3] STORE   ChromaDB keeps (id, text, vector, metadata) in a collection
    [4] SEARCH  the question is embedded the same way; ChromaDB returns the
                top-K stored vectors closest to it (cosine distance)
    [5] TEST    6 questions, with an automatic relevance check against hand-labelled gold files
    [6] SEMANTIC vs KEYWORD  where vector search finds what keyword matching cannot

Run (needs the real E5 model; the first run downloads ~470 MB):
    uv run python assignment/part_a/a1_rag_pipeline_walkthrough.py
"""

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, str(Path(__file__).parent))

import chromadb
from eval_set import WALKTHROUGH

from server.config import CONFIG
from server.embeddings import E5_DOCUMENT_PREFIX, E5_QUERY_PREFIX, backend_name, get_embedding_function

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "data" / "documents"
TOP_K = 3


def banner(text: str) -> None:
    print("\n" + "=" * 72 + f"\n{text}\n" + "=" * 72)


def keyword_search(files: dict[str, str], question: str) -> list[tuple[str, int]]:
    """Naive keyword matching: count how many distinct question words appear in each file."""
    stop = {"i", "a", "the", "is", "it", "to", "do", "you", "my", "can", "we", "of", "and", "or",
            "want", "because", "there", "what", "how", "in", "on", "for", "have", "are", "be", "some"}
    words = {w for w in re.findall(r"[a-z]+", question.lower()) if w not in stop}
    scored = [(name, sum(1 for w in words if re.search(rf"\b{w}\b", text.lower())))
              for name, text in files.items()]
    return sorted(scored, key=lambda x: -x[1])


def main() -> None:
    banner(f"Embedding backend: {backend_name()}")
    if backend_name() != "e5":
        print("WARNING: not the real E5 model. Relevance/semantic results below are NOT valid for the report.")

    # [1] LOAD -----------------------------------------------------------------------
    banner("[1] LOAD - read the source documents")
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.txt"))}
    for name, text in files.items():
        print(f"  {name:20} {len(text):5} chars")
    print(f"  -> {len(files)} documents (one file = one item in the baseline index)")

    # [2] EMBED ----------------------------------------------------------------------
    banner("[2] EMBED - text -> vector")
    ef = get_embedding_function()
    sample = ef([E5_DOCUMENT_PREFIX + files["faq.txt"]])[0]
    print(f"  model        : {CONFIG['embedding_model']}")
    print(f"  dimensions   : {len(sample)}")
    print(f"  faq.txt[:6]  : {[round(float(x), 4) for x in sample[:6]]} ...")
    print("  'passage: ' / 'query: ' prefixes mark stored text vs questions (E5 requirement)")

    # [3] STORE ----------------------------------------------------------------------
    banner("[3] STORE - ChromaDB collection (in memory for this demo)")
    collection = chromadb.Client().create_collection(name="cafe_walkthrough", embedding_function=ef)
    collection.add(ids=list(files), documents=[E5_DOCUMENT_PREFIX + t for t in files.values()],
                   metadatas=[{"source": n} for n in files])
    print(f"  collection.count() = {collection.count()}   (id = file name, metadata = {{'source': file}})")

    # [4] SEARCH + [5] TEST ----------------------------------------------------------
    banner(f"[4/5] SEARCH - top_k = {TOP_K}, with relevance check against the hand-labelled gold file")
    for q, gold_file, gold_section in WALKTHROUGH:
        res = collection.query(query_texts=[E5_QUERY_PREFIX + q], n_results=TOP_K)
        ids, dists = res["ids"][0], res["distances"][0]
        rank = ids.index(gold_file) + 1 if gold_file in ids else None
        verdict = {1: "RELEVANT  (gold file is rank 1)", 2: "PARTIAL   (gold file is rank 2)",
                   3: "PARTIAL   (gold file is rank 3)"}.get(rank, "MISS      (gold file not in top-k)")
        print(f"\n  Q: {q}\n     gold: {gold_file} > {gold_section}")
        for i, (doc_id, d) in enumerate(zip(ids, dists), 1):
            print(f"     {i}. {doc_id:20} distance={d:.3f}")
        print(f"     -> {verdict}")

    # [6] SEMANTIC vs KEYWORD --------------------------------------------------------
    banner("[6] SEMANTIC vs KEYWORD matching")
    for q, expect in [("Can I bring my pet?", "faq.txt"),
                      ("I want something warm to drink because it is freezing outside", "menu_drinks.txt")]:
        kw = keyword_search(files, q)
        res = collection.query(query_texts=[E5_QUERY_PREFIX + q], n_results=1)
        top = res["ids"][0][0]
        print(f"\n  Q: {q}")
        print(f"     keyword matching top result : {kw[0][0]} (matched {kw[0][1]} words)"
              f"{'' if kw[0][1] else '  <- nothing matched at all'}")
        print(f"     vector search top result    : {top} (distance {res['distances'][0][0]:.3f})   expected: {expect}")
        words = [w for w in re.findall(r"[a-z]+", q.lower()) if len(w) > 3]
        text = files[top].lower()
        print(f"     query words that literally appear in {top}: {[w for w in words if w in text]}")


if __name__ == "__main__":
    main()
