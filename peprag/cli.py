"""Command line:  peprag build | ask | eval"""
from __future__ import annotations

import argparse
import json
import sys


def _embedder(args):
    if not args.dense:
        return None
    from .dense import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(args.embedding_model)


def _load(args):
    from .index import SearchIndex

    reranker = None
    if getattr(args, "rerank", False):
        from .rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker()
    return SearchIndex.load(args.index, embedder=_embedder(args), reranker=reranker)


def _llm(args):
    if args.no_llm:
        return None
    from .generate import OllamaLLM

    llm = OllamaLLM(args.model)
    if not llm.available():
        print("Ollama is not running: using extractive answers (start it with `ollama serve`).",
              file=sys.stderr)
        return None
    return llm


def main(argv=None):
    from .dense import DEFAULT_MODEL

    p = argparse.ArgumentParser(prog="peprag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("build", "ask", "eval"):
        sp = sub.add_parser(name)
        sp.add_argument("--index", default="index")
        sp.add_argument("--dense", action="store_true", help="use embeddings (hybrid search)")
        sp.add_argument("--embedding-model", default=DEFAULT_MODEL)
        if name != "build":
            sp.add_argument("--rerank", action="store_true", help="cross-encoder reranking")
            sp.add_argument("--model", default=None, help="Ollama model, e.g. llama3.2:3b")
            sp.add_argument("--no-llm", action="store_true", help="extractive answers only")
            sp.add_argument("-k", type=int, default=5)
    sub.choices["build"].add_argument("--peps", default="data/peps/peps", help="python/peps checkout")
    sub.choices["ask"].add_argument("question")
    sub.choices["ask"].add_argument("--json", action="store_true")
    sub.choices["eval"].add_argument("--questions", default="eval/questions.jsonl")
    sub.choices["eval"].add_argument("--answers", action="store_true", help="also evaluate answers")
    sub.choices["eval"].add_argument("--min-recall-at-5", type=float, default=0.0,
                                     help="exit with an error below this (used in CI)")
    args = p.parse_args(argv)

    if args.cmd == "build":
        from .index import SearchIndex

        index = SearchIndex.build(args.peps, embedder=_embedder(args))
        index.save(args.index)
        print(f"Indexed {len(index.chunks)} chunks from {len({c.pep for c in index.chunks})} PEPs "
              f"({index.mode}) -> {args.index}/")
        return

    from .pipeline import RagPipeline

    index = _load(args)
    if args.cmd == "ask":
        answer = RagPipeline(index, _llm(args), k=args.k).ask(args.question)
        if args.json:
            print(answer.to_json())
            return
        print(answer.text)
        if not answer.grounded:
            print("\n⚠️  Warning: the answer is not fully backed by citations.")
        for i, c in enumerate(answer.contexts, start=1):
            mark = "*" if c in answer.sources else " "
            print(f"{mark}[{i}] {c.citation}  {c.url}")
        return

    from .evaluate import answer_metrics, load_questions, retrieval_metrics

    questions = load_questions(args.questions)
    result = retrieval_metrics(index, questions)
    if args.answers:
        result["answers"] = answer_metrics(RagPipeline(index, _llm(args), k=args.k), questions)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["recall@5"] < args.min_recall_at_5:
        sys.exit(f"recall@5 {result['recall@5']} is below {args.min_recall_at_5}")


if __name__ == "__main__":
    main()
