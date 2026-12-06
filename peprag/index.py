"""Builds, saves and loads the search index (chunks + BM25 + optional embeddings)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .chunking import Chunk, chunk_corpus
from .corpus import load_corpus
from .dense import DenseIndex, Embedder
from .fusion import reciprocal_rank_fusion


class SearchIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray | None = None,
                 embedder: Embedder | None = None, reranker=None):
        self.chunks = chunks
        self.bm25 = BM25([c.embedding_text() for c in chunks])
        self.dense = DenseIndex(vectors, embedder) if vectors is not None and embedder else None
        self.reranker = reranker

    @property
    def mode(self) -> str:
        return "hybrid" if self.dense else "bm25"

    # --- building ------------------------------------------------------------------------
    @classmethod
    def build(cls, peps_dir: str | Path, embedder: Embedder | None = None, **chunk_kwargs) -> SearchIndex:
        chunks = chunk_corpus(load_corpus(peps_dir), **chunk_kwargs)
        vectors = embedder.embed_documents([c.embedding_text() for c in chunks]) if embedder else None
        return cls(chunks, vectors, embedder)

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in self.chunks)
        meta = {"n_chunks": len(self.chunks), "embedder": self.dense.embedder.name if self.dense else None}
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self.dense:
            np.save(d / "vectors.npy", self.dense.vectors)

    @classmethod
    def load(cls, directory: str | Path, embedder: Embedder | None = None, reranker=None) -> SearchIndex:
        d = Path(directory)
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        vectors = None
        if embedder is not None and meta.get("embedder"):
            if meta["embedder"] != embedder.name:
                raise ValueError(f"Index was built with {meta['embedder']}, not {embedder.name}")
            vectors = np.load(d / "vectors.npy")
        return cls(chunks, vectors, embedder, reranker)

    # --- searching -----------------------------------------------------------------------
    def search(self, query: str, k: int = 5, candidates: int = 30) -> list[tuple[Chunk, float]]:
        """BM25 (+ dense via RRF when available), optionally reranked by a cross-encoder."""
        bm25_hits = self.bm25.search(query, candidates)
        if self.dense:
            dense_hits = self.dense.search(query, candidates)
            fused = reciprocal_rank_fusion([[i for i, _ in bm25_hits], [i for i, _ in dense_hits]])
        else:
            fused = bm25_hits
        top = fused[: max(k, 20) if self.reranker else k]
        if self.reranker and top:
            scores = self.reranker.rerank(query, [self.chunks[i].embedding_text() for i, _ in top])
            top = sorted(zip((i for i, _ in top), scores), key=lambda x: -x[1])
        return [(self.chunks[i], s) for i, s in top[:k]]

    def coverage(self, query: str, hits: list[tuple[Chunk, float]]) -> float:
        """Share of the question's vocabulary, weighted by rarity (IDF), found in the best hit.

        Raw BM25 scores do not separate answerable from off-topic questions (an off-topic
        question can share one rare word with a PEP). Coverage does: "How do I bake
        sourdough bread?" matches at most half its weighted terms in any PEP passage.
        """
        from .bm25 import tokenize

        weights = {t: self.bm25.idf.get(t, 0.0) for t in set(tokenize(query))}
        total = sum(weights.values())
        if not total or not hits:
            return 0.0
        best = 0.0
        for chunk, _ in hits[:3]:
            terms = set(tokenize(chunk.embedding_text()))
            best = max(best, sum(w for t, w in weights.items() if t in terms) / total)
        return best
