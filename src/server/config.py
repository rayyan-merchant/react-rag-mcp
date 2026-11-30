"""
Settings

Read from the environment when set, otherwise fall back to a default.
Kept as one plain dictionary.
"""

import os
from pathlib import Path

# The project root, two levels above this file.
PROJECT_ROOT = Path(__file__).parent.parent.parent

CONFIG = {
    # Where the text files live
    "documents_path": Path(os.environ.get(
        "RAG_DOCUMENTS_PATH",
        PROJECT_ROOT / "data" / "documents"
    )),

    # Where ChromaDB keeps its data
    "chroma_path": Path(os.environ.get(
        "RAG_CHROMA_PATH",
        PROJECT_ROOT / "chroma_db"
    )),

    # Which model Ollama should run
    "ollama_model": os.environ.get("OLLAMA_MODEL", "qwen3:4b"),

    # The embedding model. Downloaded from Hugging Face on first use, ~470MB.
    "embedding_model": "intfloat/multilingual-e5-small",

    # Collection names. "documents" = baseline (one file = one item, from the
    # starter). "sections" = Part A improvement (one heading = one chunk).
    "documents_collection": "documents",
    "sections_collection": "sections",

    # Application-level relevance gate for search_sections (Part C safeguard).
    # If set (e.g. RAG_MAX_DISTANCE=0.22) and the best hit is farther than this,
    # the tool says nothing relevant was found instead of returning weak hits.
    # Unset by default: calibrate it with assignment/part_c/calibrate_threshold.py.
    "max_distance": (float(os.environ["RAG_MAX_DISTANCE"])
                     if os.environ.get("RAG_MAX_DISTANCE") else None),
}
