"""Streamlit UI:  streamlit run app.py"""
import streamlit as st

from peprag.generate import OllamaLLM
from peprag.index import SearchIndex
from peprag.pipeline import RagPipeline

st.set_page_config(page_title="PEP Docs RAG", page_icon="🐍", layout="wide")
st.title("🐍 Ask the PEPs")
st.caption("Answers from Python Enhancement Proposals, with citations. Everything runs locally.")

with st.sidebar:
    st.header("Settings")
    use_dense = st.toggle("Hybrid search (BM25 + embeddings)", value=False,
                          help="Needs an index built with `peprag build --dense`.")
    use_rerank = st.toggle("Cross-encoder reranking", value=False)
    k = st.slider("Excerpts given to the model", 3, 10, 5)
    model = st.text_input("Ollama model", "llama3.2:3b")


@st.cache_resource(show_spinner="Loading index…")
def load_index(dense: bool, rerank: bool) -> SearchIndex:
    embedder = reranker = None
    if dense:
        from peprag.dense import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
    if rerank:
        from peprag.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker()
    return SearchIndex.load("index", embedder=embedder, reranker=reranker)


try:
    index = load_index(use_dense, use_rerank)
except FileNotFoundError:
    st.error("No index found. Run `python -m peprag build` first (see README).")
    st.stop()

llm = OllamaLLM(model)
if not llm.available():
    st.warning("Ollama is not running, so answers are extractive (quoted sentences). "
               "Start it with `ollama serve` and `ollama pull " + model + "`.")
    llm = None

question = st.text_input("Question", placeholder="What does the walrus operator := do?")
if question:
    with st.spinner("Searching and answering…"):
        answer = RagPipeline(index, llm, k=k).ask(question)
    if answer.abstained:
        st.info(answer.text)
    else:
        st.markdown(answer.text)
        if not answer.grounded:
            st.warning("This answer is not fully backed by citations. Check the sources.")
    st.caption(f"mode: {answer.mode} · search: {index.mode}{' + rerank' if use_rerank else ''}")
    st.subheader("Sources")
    for i, c in enumerate(answer.contexts, start=1):
        cited = "✅ cited · " if c in answer.sources else ""
        with st.expander(f"[{i}] {c.citation}  ({cited}{c.status})"):
            st.markdown(f"[Open {c.url}]({c.url})")
            st.text(c.text)
