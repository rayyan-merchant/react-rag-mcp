"""
Part C helper: can a distance threshold tell "the documents cover this" from "they don't"?

For each question we take the BEST (smallest) distance over the section chunks. If every in-scope
question scores lower than every out-of-scope question, any value in between is a safe
RAG_MAX_DISTANCE. If the ranges overlap, a threshold alone is unreliable (E5 distances are
compressed into a narrow band) and the prompt-level safeguard + citation check must carry the load.

    uv run python assignment/part_c/calibrate_threshold.py
"""

import os
import sys
from pathlib import Path
from statistics import median

os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part_a"))

import chromadb
from eval_set import EVAL_SET

from server.chunker import chunk_directory
from server.embeddings import E5_DOCUMENT_PREFIX, E5_QUERY_PREFIX, backend_name, get_embedding_function

DOCS = Path(__file__).resolve().parents[2] / "data" / "documents"

OUT_OF_SCOPE = [
    "Do you serve alcohol or cocktails?", "Do you sell gift cards?", "Do you have a loyalty card?",
    "Can I book the cafe for a private party?", "Do you deliver to my house?", "Do you sell coffee beans to take home?",
    "What is the capital of France?", "How do I reset my router?", "Is there a lift to the second floor?",
    "Do you have a vegan cheesecake?",
]


def best_distance(collection, question: str) -> float:
    return collection.query(query_texts=[E5_QUERY_PREFIX + question], n_results=1)["distances"][0][0]


def main() -> None:
    print(f"Embedding backend: {backend_name()}" + ("" if backend_name() == "e5" else "   (NOT the real model - plumbing only)"))
    chunks = chunk_directory(DOCS)
    col = chromadb.Client().create_collection("calib", embedding_function=get_embedding_function())
    col.add(ids=[c.id for c in chunks], documents=[E5_DOCUMENT_PREFIX + c.text for c in chunks],
            metadatas=[c.metadata for c in chunks])

    inside = sorted((best_distance(col, q), q) for q, _, _ in EVAL_SET)
    outside = sorted((best_distance(col, q), q) for q in OUT_OF_SCOPE)
    for label, rows in (("IN-SCOPE (documents should answer)", inside), ("OUT-OF-SCOPE (documents do not answer)", outside)):
        d = [x for x, _ in rows]
        print(f"\n{label}: min {min(d):.3f}  median {median(d):.3f}  max {max(d):.3f}")
        for dist, q in rows:
            print(f"   {dist:.3f}  {q}")

    hi_in, lo_out = max(x for x, _ in inside), min(x for x, _ in outside)
    print()
    if hi_in < lo_out:
        print(f"SEPARABLE: worst in-scope {hi_in:.3f} < best out-of-scope {lo_out:.3f}. "
              f"Use RAG_MAX_DISTANCE={(hi_in + lo_out) / 2:.3f}")
    else:
        print(f"NOT SEPARABLE: worst in-scope {hi_in:.3f} >= best out-of-scope {lo_out:.3f}. "
              "A distance threshold alone would wrongly refuse real questions or accept unanswerable ones; "
              "rely on --prompt strict (NOT_IN_DOCUMENTS) and the citation check, and say so in the report.")


if __name__ == "__main__":
    main()
