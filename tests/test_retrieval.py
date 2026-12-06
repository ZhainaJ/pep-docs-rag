import numpy as np

from peprag.bm25 import BM25, light_stem, tokenize
from peprag.fusion import reciprocal_rank_fusion
from peprag.index import SearchIndex


def test_tokenizer_drops_stopwords_and_stems():
    assert tokenize("How do the Decorators work?") == ["decorator", "work"]
    assert light_stem("classes") == "class" and light_stem("class") == "class"


def test_bm25_prefers_rare_matching_terms():
    bm = BM25(["the walrus operator assigns", "the line length limit", "operator overloading"])
    assert bm.search("walrus operator", k=1)[0][0] == 0
    assert bm.search("nothing matches here xyz") == []


def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert [d for d, _ in fused][:2] == [1, 3]


class FakeEmbedder:
    """Bag-of-letters 'embedding': deterministic, no model download."""
    name = "fake"

    def _vec(self, text):
        v = np.zeros(26, dtype=np.float32)
        for ch in text.lower():
            if "a" <= ch <= "z":
                v[ord(ch) - 97] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


def test_index_roundtrip_and_hybrid(peps_dir, tmp_path):
    idx = SearchIndex.build(peps_dir, embedder=FakeEmbedder())
    assert idx.mode == "hybrid"
    idx.save(tmp_path / "index")
    loaded = SearchIndex.load(tmp_path / "index", embedder=FakeEmbedder())
    assert len(loaded.chunks) == len(idx.chunks)
    top, _ = loaded.search("maximum line length 79 characters", k=1)[0]
    assert top.pep == 8


def test_bm25_only_index_ignores_missing_vectors(peps_dir, tmp_path):
    SearchIndex.build(peps_dir).save(tmp_path / "i")
    assert SearchIndex.load(tmp_path / "i").mode == "bm25"


def test_reranker_reorders(peps_dir):
    class ReverseAlphabet:
        def rerank(self, query, texts):
            return [-ord(t[0]) for t in texts]

    idx = SearchIndex.build(peps_dir)
    idx.reranker = ReverseAlphabet()
    hits = idx.search("python code line length naming", k=3)
    firsts = [c.embedding_text()[0] for c, _ in hits]
    assert firsts == sorted(firsts)
