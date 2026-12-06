# 🐍 PEP Docs RAG: ask the Python Enhancement Proposals

A fully local retrieval-augmented generation (RAG) system that answers questions about
Python from the 714 public-domain PEPs. Every answer cites the PEP and section it came from.
No API keys are needed, and nothing leaves your machine.

```text
$ peprag ask "How do exception groups and except* work?" --no-llm -k 3
We are proposing to introduce a new variant of the try..except syntax to simplify working with exception groups. [1] With the new syntax, an except* clause can match a subgroup of the exception group that was raised, while the remaining part is matched by following except* clauses. [1] In other words, a single exception group can cause several except* clauses to execute, but each such clause executes at most once (for all matching exceptions from the group) and each exception is either handled by exactly one clause (the first one that matches its type) or is reraised at the end. [1]
*[1] PEP 654 — except*  https://peps.python.org/pep-0654/
 [2] PEP 654 — Extend ``except`` to Handle Exception Groups  https://peps.python.org/pep-0654/
 [3] PEP 654 — A New ``except`` Alternative  https://peps.python.org/pep-0654/
```
_Real output in extractive mode (no LLM). With Ollama running, a local model writes the
answer from the same excerpts and must cite them the same way._

## How it works

```mermaid
flowchart LR
    A[python/peps<br/>reST sources] --> B[Licence filter<br/>public domain / CC0]
    B --> C[reST cleaning +<br/>section-aware chunks]
    C --> D[(BM25 index)]
    C --> E[(Embeddings<br/>bge-small, optional)]
    Q[Question] --> D & E
    D & E --> F[Reciprocal Rank<br/>Fusion]
    F --> G[Cross-encoder<br/>rerank, optional]
    G --> H{Coverage<br/>check}
    H -- off-topic --> X["I couldn't find this"]
    H --> I[Local LLM via Ollama<br/>numbered excerpts]
    I --> J[Citation check<br/>flag invented sources]
```

| Step | What | Why |
|---|---|---|
| Ingestion | Parses each PEP's header, splits at reST headings, strips markup (`:pep:` roles, footnotes, directives) | One chunk never spans two sections, so every citation points to a real section |
| Licensing | Keeps only PEPs whose Copyright section says public domain or CC0 (714 of 748) | The corpus can be redistributed safely |
| Chunking | ~220 words, whole paragraphs, 40-word overlap for long paragraphs; PEP title and section prepended | Context-rich chunks rank better than bare paragraphs |
| Keyword search | BM25 written from scratch (`peprag/bm25.py`) | Exact names like `TypedDict`, `__init_subclass__` or `except*` need lexical matching |
| Semantic search | `BAAI/bge-small-en-v1.5`, L2-normalised, so cosine = dot product and k-NN is one `matrix @ query` | Finds paraphrases ("walrus operator" ↔ "assignment expression") |
| Fusion | Reciprocal Rank Fusion, `Σ 1/(60 + rank)` | BM25 scores and cosine similarities live on different scales; ranks don't |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` on the top 20 | Reads question and passage together; more precise than embeddings |
| Abstention | IDF-weighted share of the question's words present in the best passages | Off-topic questions never reach the LLM, which prevents confident hallucinations |
| Generation | Ollama (`llama3.2:3b` by default), temperature 0; the prompt requires `[n]` citations and treats excerpts as data, not instructions | Grounded, reproducible, resistant to prompt injection in the corpus |
| Verification | Every `[n]` must refer to a retrieved excerpt; answers with none or invalid ones are flagged | Catches invented sources |

## Evaluation
`eval/questions.jsonl` holds 50 questions with the PEP(s) that answer them, plus 6 questions
the PEPs cannot answer (Kubernetes, sourdough, ...). Every gold PEP was checked to be in the
corpus and to mention the topic.

**Retrieval, BM25 only** (measured; also enforced in CI):

| Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| 0.60 | 0.86 | 0.94 | 0.98 | 0.739 |

**Answering, extractive mode (no LLM):** abstained on 6/6 off-topic questions, wrongly
abstained on 0/50, 100% of answers grounded, 78% cite a gold PEP.

Hybrid and reranked results depend on downloading the embedding models. Measure them on your
machine with `peprag eval --dense --rerank` and add them here.

> Caveats: 50 questions is a small set, and the abstention threshold (0.55) was calibrated on
> it, so expect some off-topic questions with technical words to slip through to the LLM, which
> is told to abstain too.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dense,ui]"           # or just  pip install -e .  for BM25-only
scripts/fetch_peps.sh                  # PEP sources at a pinned commit -> data/peps
peprag build --dense                   # ~15k chunks; a few minutes on a laptop CPU

# local LLM (https://ollama.com)
ollama pull llama3.2:3b

peprag ask "What does the walrus operator := do?" --dense --rerank
peprag eval --dense --rerank --answers
streamlit run app.py                   # web UI
```
Without Ollama running, `ask` falls back to **extractive** answers: the best-matching sentences,
quoted with citations.

## Project layout
```
peprag/corpus.py     licence filter, header parsing, reST cleaning, section split
peprag/chunking.py   section-aware chunks with citations and URLs
peprag/bm25.py       BM25 from scratch
peprag/dense.py      sentence-transformers embeddings, exact k-NN
peprag/fusion.py     Reciprocal Rank Fusion
peprag/rerank.py     cross-encoder reranker
peprag/index.py      build / save / load / search, coverage score
peprag/generate.py   Ollama client, prompt, citation check, extractive fallback
peprag/pipeline.py   retrieve → abstain? → generate → verify
peprag/evaluate.py   Recall@k, MRR, abstention and grounding metrics
app.py               Streamlit UI
tests/               19 tests (scripted LLM and fake embedder, no downloads)
```

## Tests
```bash
pip install -e ".[dev]" && pytest
```
The tests use a scripted LLM and a deterministic fake embedder, so they run in a second with no
model downloads. CI also downloads the PEPs and fails if BM25 Recall@5 drops below 0.90.

## Licence
Code: MIT. PEP texts: public domain / CC0, as stated in each PEP. Only those PEPs are indexed.
