"""Three ways to find the chunks that are relevant to a question.

BM25     : keyword matching with term-frequency saturation and length normalisation.
Vector   : each chunk becomes a dense vector; similar meaning-bearing words give similar vectors.
Hybrid   : merge the two rankings with Reciprocal Rank Fusion.

The embedder is pluggable. HashingEmbedder needs no download. SentenceTransformerEmbedder
(optional extra) gives real semantic embeddings.
"""

import hashlib
import math
from collections import Counter
from typing import Protocol

import numpy as np

from .chunking import Chunk
from .text import tokenize


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        # "+1" inside the log keeps idf positive even for words that appear in most chunks
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    s += self.idf[t] * tf * (self.k1 + 1) / norm
            out.append(s)
        return out

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda p: -p[1])
        return [(i, s) for i, s in ranked[:k] if s > 0]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Feature hashing of words and word pairs into a fixed-size, length-normalised vector."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str):
        toks = tokenize(text)
        yield from toks
        yield from (f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False))

    def embed(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = int.from_bytes(
                    hashlib.md5(f.encode(), usedforsecurity=False).digest()[:8], "big"
                )  # a hash for bucketing, not security
                sign = 1.0 if (h >> 40) & 1 else -1.0  # random sign reduces collision bias
                mat[row, h % self.dim] += sign
            mat[row] = np.sign(mat[row]) * np.sqrt(np.abs(mat[row]))  # sublinear term frequency
            norm = np.linalg.norm(mat[row])
            if norm:
                mat[row] /= norm
        return mat


class SentenceTransformerEmbedder:  # pragma: no cover - needs the optional dependency and a model download
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


# Cosine similarities below this are treated as "no match". 0.05 suits the hashing embedder, where unrelated
# texts score about 0.00 to 0.10 only by chance; a real embedding model needs a higher value (around 0.2).
DEFAULT_MIN_SIMILARITY = 0.05


class VectorIndex:
    def __init__(self, texts: list[str], embedder: Embedder, min_similarity: float = DEFAULT_MIN_SIMILARITY):
        self.embedder = embedder
        self.min_similarity = min_similarity
        self.matrix = embedder.embed(texts)

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """Top k by cosine similarity (every row is unit length). Chunks below `min_similarity` are left out,
        so an unrelated question is not padded with arbitrary passages."""
        if len(self.matrix) == 0:
            return []
        q = self.embedder.embed([query])[0]
        sims = self.matrix @ q
        order = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in order if sims[i] > self.min_similarity]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda p: -p[1])


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        mode: str = "hybrid",
        embedder: Embedder | None = None,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ):
        if mode not in ("bm25", "vector", "hybrid"):
            raise ValueError("mode must be bm25, vector or hybrid")
        self.chunks, self.mode = chunks, mode
        texts = [c.text for c in chunks]
        self.bm25 = BM25(texts) if mode in ("bm25", "hybrid") else None
        self.vector = (
            VectorIndex(texts, embedder or HashingEmbedder(), min_similarity) if mode in ("vector", "hybrid") else None
        )

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.mode == "bm25":
            hits = self.bm25.search(query, k)
        elif self.mode == "vector":
            hits = self.vector.search(query, k)
        else:
            pool = max(k * 3, 10)
            lexical = [i for i, _ in self.bm25.search(query, pool)]
            semantic = [i for i, _ in self.vector.search(query, pool)]
            hits = reciprocal_rank_fusion([lexical, semantic])[:k]
        return [(self.chunks[i], s) for i, s in hits]
