"""
Part A (point 5): propose, implement and MEASURE one retrieval improvement.

Hypothesis
    The baseline stores one file = one vector. Each file mixes several unrelated
    topics (the FAQ covers Wi-Fi, payment, animals, lost property...), so (a) one
    vector must average them and (b) a hit returns the whole file, burying the
    answer in unrelated text. Splitting each file at its headings into small
    chunks WITH METADATA (source, section, category) should rank the right
    passage higher and return far less irrelevant text.

Compared on the same 15 hand-labelled questions (eval_set.py):
    BASELINE   whole-file items, top_k = 1 and 3        (starter's `search` tool)
    IMPROVED   section chunks with metadata, top_k = 1 and 3   (new `search_sections` tool)

Metrics
    file hit@k      the gold FILE is among the top-k results
    section hit@k   the gold SECTION is among the top-k results (chunks only; a whole
                    file cannot point at a section)
    MRR             mean reciprocal rank of the gold file (1.0 = always rank 1)
    context chars   average characters handed to the LLM per question
    focus           share of returned characters that are the gold section (higher = less noise)

Run (real E5 model needed for reportable numbers):
    uv run python assignment/part_a/a2_improvement_eval.py
"""

import os
import sys
from pathlib import Path
from statistics import mean

os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, str(Path(__file__).parent))

import chromadb
from eval_set import EVAL_SET

from server.chunker import chunk_directory
from server.embeddings import E5_DOCUMENT_PREFIX, E5_QUERY_PREFIX, backend_name, get_embedding_function

DOCS = Path(__file__).resolve().parents[2] / "data" / "documents"


def build():
    ef = get_embedding_function()
    client = chromadb.Client()
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.txt"))}
    base = client.create_collection("baseline", embedding_function=ef)
    base.add(ids=list(files), documents=[E5_DOCUMENT_PREFIX + t for t in files.values()],
             metadatas=[{"source": n} for n in files])
    chunks = chunk_directory(DOCS)
    imp = client.create_collection("improved", embedding_function=ef)
    imp.add(ids=[c.id for c in chunks], documents=[E5_DOCUMENT_PREFIX + c.text for c in chunks],
            metadatas=[c.metadata for c in chunks])
    gold_len = {}
    for c in chunks:
        # A stored section chunk repeats the file title. In a whole-file result
        # that title appears only once, before the first section, so do not count
        # it again as part of every gold section in the baseline focus metric.
        section_len = len(c.text)
        if c.metadata["section"] != "(whole file)":
            section_len -= len(c.metadata["title"]) + 2
        gold_len[(c.metadata["source"], c.metadata["section"])] = section_len
    return base, imp, gold_len


def evaluate(collection, k: int, chunked: bool, gold_len: dict) -> dict:
    file_hit, sec_hit, rr, ctx, focus, per_q = [], [], [], [], [], []
    for q, gold_file, gold_sec in EVAL_SET:
        res = collection.query(query_texts=[E5_QUERY_PREFIX + q], n_results=k)
        sources = [m["source"] for m in res["metadatas"][0]]
        sections = [m.get("section") for m in res["metadatas"][0]]
        returned = sum(len(d) - len(E5_DOCUMENT_PREFIX) for d in res["documents"][0])
        file_hit.append(gold_file in sources)
        rr.append(1 / (sources.index(gold_file) + 1) if gold_file in sources else 0.0)
        hit_sec = chunked and any(s == gold_file and sec == gold_sec for s, sec in zip(sources, sections))
        sec_hit.append(bool(hit_sec))
        ctx.append(returned)
        # gold section's characters that were actually returned / all characters returned
        # (whole-file: the gold section is inside the file if the file was returned;
        #  chunked: only counts if the gold SECTION itself was returned)
        contains_gold = hit_sec if chunked else (gold_file in sources)
        gold_chars = gold_len[(gold_file, gold_sec)] if contains_gold else 0
        focus.append(min(1.0, gold_chars / returned) if returned else 0.0)
        per_q.append((q, gold_file, sources[0], sections[0]))
    return {"file_hit": mean(file_hit), "sec_hit": mean(sec_hit) if chunked else None,
            "mrr": mean(rr), "ctx": mean(ctx), "focus": mean(focus), "per_q": per_q}


def fmt(x, pct=True):
    return "  n/a " if x is None else (f"{x*100:5.1f}%" if pct else f"{x:6.2f}")


def main() -> None:
    print(f"Embedding backend: {backend_name()}")
    if backend_name() != "e5":
        print("WARNING: not the real E5 model - these numbers are for plumbing checks only.\n")
    base, imp, gold_len = build()
    print(f"baseline items: {base.count()}   improved chunks: {imp.count()}   questions: {len(EVAL_SET)}\n")

    rows = [("BASELINE  whole files, k=1", evaluate(base, 1, False, gold_len)),
            ("BASELINE  whole files, k=3", evaluate(base, 3, False, gold_len)),
            ("IMPROVED  sections,    k=1", evaluate(imp, 1, True, gold_len)),
            ("IMPROVED  sections,    k=3", evaluate(imp, 3, True, gold_len))]
    print(f"{'configuration':28} {'file hit':>9} {'sect hit':>9} {'MRR':>7} {'ctx chars':>10} {'focus':>7}")
    print("-" * 76)
    for name, r in rows:
        print(f"{name:28} {fmt(r['file_hit']):>9} {fmt(r['sec_hit']):>9} {fmt(r['mrr'], False):>7} "
              f"{r['ctx']:10.0f} {fmt(r['focus']):>7}")

    print("\nPer-question top-1 result, improved (k=3 run):")
    for q, gold_file, got_file, got_sec in rows[3][1]["per_q"]:
        mark = "ok  " if got_file == gold_file else "MISS"
        print(f"  [{mark}] {q[:58]:58} -> {got_file} > {got_sec}")

    print("\nHow to read this: the improvement helps if 'sect hit'/'MRR' rise AND 'ctx chars' falls "
          "(less irrelevant text for the LLM). Report honest numbers, including any questions it gets wrong.")


if __name__ == "__main__":
    main()
