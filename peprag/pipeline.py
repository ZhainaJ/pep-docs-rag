"""retrieve → (abstain?) → generate → check citations."""
from __future__ import annotations

from .generate import LLM, NOT_FOUND, SYSTEM_PROMPT, Answer, build_prompt, check_citations, extractive_answer
from .index import SearchIndex


class RagPipeline:
    def __init__(self, index: SearchIndex, llm: LLM | None = None, k: int = 5, min_coverage: float = 0.55):
        self.index = index
        self.llm = llm
        self.k = k
        # If the best passages contain less than this share of the question's (IDF-weighted)
        # vocabulary, the PEPs most likely do not cover the topic, and answering anyway is how
        # RAG systems hallucinate. On eval/questions.jsonl in-scope questions score >= 0.61 and
        # out-of-scope ones <= 0.53. The LLM can still abstain on its own above the threshold.
        self.min_coverage = min_coverage

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Empty question")
        hits = self.index.search(question, k=self.k)
        contexts = [c for c, _ in hits]
        if not contexts or self.index.coverage(question, hits) < self.min_coverage:
            return Answer(question, NOT_FOUND, [], contexts, grounded=True, abstained=True,
                          mode="abstain")

        if self.llm is None:
            text, mode = extractive_answer(question, contexts, idf=self.index.bm25.idf), "extractive"
        else:
            text, mode = self.llm.chat(SYSTEM_PROMPT, build_prompt(question, contexts)), "llm"

        if NOT_FOUND.lower().rstrip(".") in text.lower():
            return Answer(question, NOT_FOUND, [], contexts, grounded=True, abstained=True, mode=mode)

        valid, invalid = check_citations(text, len(contexts))
        # An answer with no citation, or one citing an excerpt that was never shown, is not
        # trustworthy: we keep it but flag it, so the UI can warn the reader.
        grounded = bool(valid) and not invalid
        return Answer(question, text, [contexts[n - 1] for n in valid], contexts,
                      grounded=grounded, abstained=False, mode=mode)
