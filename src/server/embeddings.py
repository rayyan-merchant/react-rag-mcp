"""
Embedding-function selector.

Default: the starter project's model, intfloat/multilingual-e5-small
(real semantic embeddings, downloaded from Hugging Face on first use).

RAG_EMBEDDING_BACKEND=hashing selects a tiny offline *lexical* fallback. It
exists ONLY so the plumbing (MCP server, chunking, the agent loop, unit tests)
can run on a machine with no model download. It has no semantic understanding,
so never use it for the Part A relevance / semantic-search results.
"""

import hashlib
import math
import os
import re
from typing import Any

from chromadb import Documents, EmbeddingFunction, Embeddings

from server.config import CONFIG

BACKEND_ENV = "RAG_EMBEDDING_BACKEND"
E5_QUERY_PREFIX = "query: "
E5_DOCUMENT_PREFIX = "passage: "

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"i", "a", "an", "the", "is", "it", "to", "do", "does", "you", "your", "my", "can", "we", "of",
         "and", "or", "want", "because", "there", "what", "how", "in", "on", "for", "have", "are", "be",
         "some", "any", "at", "with", "this", "that", "me", "our", "if", "so", "but", "not", "from", "when"}


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Bag of hashed word unigrams + bigrams, L2-normalised (offline fallback)."""

    DIM = 384

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "kettle-hashing"

    def default_space(self):
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction()

    @staticmethod
    def _tokens(text: str) -> list[str]:
        text = text.lower()
        for prefix in (E5_QUERY_PREFIX, E5_DOCUMENT_PREFIX):
            if text.startswith(prefix):
                text = text[len(prefix):]
        # crude plural stripping so "dogs" ~ "dog"
        tokens = [t for t in _TOKEN.findall(text) if t not in _STOP]
        return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokens]

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vec = [0.0] * self.DIM
            tokens = self._tokens(text)
            grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
            for gram in grams:
                digest = hashlib.md5(gram.encode()).digest()
                vec[int.from_bytes(digest[:4], "little") % self.DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def backend_name() -> str:
    return os.environ.get(BACKEND_ENV, "e5").lower()


def get_embedding_function():
    """Return the embedding function chosen by RAG_EMBEDDING_BACKEND."""
    if backend_name() == "hashing":
        return HashingEmbeddingFunction()
    # Imported lazily so the hashing backend works without sentence-transformers.
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    return SentenceTransformerEmbeddingFunction(model_name=CONFIG["embedding_model"])
