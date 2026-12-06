"""Optional cross-encoder reranker: reads query and passage *together*, so it is more accurate
than embeddings, but too slow to run over the whole corpus. Used on the top ~20 candidates."""
from __future__ import annotations

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER):
        from sentence_transformers import CrossEncoder  # optional dependency

        self.model = CrossEncoder(model_name)
        self.name = model_name

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]
