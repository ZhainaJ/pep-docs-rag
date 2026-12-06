"""Dense (embedding) retrieval with a local sentence-transformers model.

Vectors are L2-normalised, so cosine similarity is just a dot product and exact
k-nearest-neighbour search is one matrix-vector multiplication: `matrix @ query`.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"   # 33M params, runs on a laptop CPU
# bge models expect this prefix on queries (not on documents): asymmetric retrieval
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name)
        self.name = model_name
        self.batch_size = batch_size
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 200).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0].astype(np.float32)


class DenseIndex:
    def __init__(self, vectors: np.ndarray, embedder: Embedder):
        self.vectors = vectors
        self.embedder = embedder

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        scores = self.vectors @ self.embedder.embed_query(query)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]
