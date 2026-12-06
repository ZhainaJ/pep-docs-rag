"""Evaluation on eval/questions.jsonl.

Retrieval (no LLM needed):
  Recall@k — share of questions where a gold PEP appears in the top-k chunks
  MRR      — mean of 1/rank of the first chunk from a gold PEP (0 if none in top-k)
Answering (needs the pipeline):
  abstention accuracy on out-of-scope questions, grounded-answer rate, cited-gold rate
"""
from __future__ import annotations

import json
from pathlib import Path


def load_questions(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieval_metrics(index, questions: list[dict], ks=(1, 3, 5, 10)) -> dict:
    answerable = [q for q in questions if q["gold"]]
    kmax = max(ks)
    recall = {k: 0 for k in ks}
    rr, misses = 0.0, []
    for q in answerable:
        ranked = [c.pep for c, _ in index.search(q["question"], k=kmax)]
        first = next((r for r, pep in enumerate(ranked, start=1) if pep in q["gold"]), None)
        for k in ks:
            recall[k] += first is not None and first <= k
        rr += 1 / first if first else 0
        if first is None or first > 5:
            misses.append({"question": q["question"], "gold": q["gold"], "top5": ranked[:5]})
    n = len(answerable)
    return {"mode": index.mode, "n_questions": n,
            **{f"recall@{k}": round(recall[k] / n, 3) for k in ks},
            "mrr@10": round(rr / n, 3), "misses_top5": misses}


def answer_metrics(pipeline, questions: list[dict]) -> dict:
    out_scope = [q for q in questions if not q["gold"]]
    in_scope = [q for q in questions if q["gold"]]
    abstain_ok = sum(pipeline.ask(q["question"]).abstained for q in out_scope)
    answers = [(q, pipeline.ask(q["question"])) for q in in_scope]
    answered = [(q, a) for q, a in answers if not a.abstained]
    grounded = sum(a.grounded for _, a in answered)
    cites_gold = sum(any(s.pep in q["gold"] for s in a.sources) for q, a in answered)
    return {
        "abstained_on_out_of_scope": f"{abstain_ok}/{len(out_scope)}",
        "wrongly_abstained_on_in_scope": f"{len(in_scope) - len(answered)}/{len(in_scope)}",
        "grounded_answer_rate": round(grounded / max(len(answered), 1), 3),
        "cites_gold_pep_rate": round(cites_gold / max(len(answered), 1), 3),
    }
