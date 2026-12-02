"""Evaluation on a labelled question set (``data/eval/questions.jsonl``).

Each line: ``{"id", "question", "gold_url", "gold_phrase"}``; ``gold_url`` is null for questions
the corpus cannot answer (the assistant should refuse).

Metrics
* retrieval: Hit@1/3/5 and MRR of the gold page, before reranking (vector search only) and after
* answer support: the answer contains the gold phrase (accent- and case-insensitive)
* citation validity: every [Source n] refers to a provided source
* refusal precision / recall on the unanswerable questions
* latency per stage (median, p95)

The original project scored relevance and faithfulness with an LLM judge (FLAN-T5-Large) on 10
questions. A judge can be plugged in through the ``Judge`` protocol; none is run by default
because a small judge model's 1-5 scores are noisy and need human spot checks.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Protocol

from .config import ROOT, Settings
from .generate import citations_valid
from .logging_setup import configure_logging
from .pipeline import RAGPipeline
from .text import fold


class Judge(Protocol):
    def score(self, question: str, answer: str, context: list[str]) -> dict[str, float]: ...


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _rank_of(urls: list[str], gold: str) -> int | None:
    seen: list[str] = []
    for url in urls:
        if url not in seen:
            seen.append(url)
    return seen.index(gold) + 1 if gold in seen else None


def _hits(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def _mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def evaluate(pipeline: RAGPipeline, questions: list[dict]) -> dict:
    vector_ranks, reranked_ranks, rows = [], [], []
    supported = valid = 0
    refusal_tp = refusal_fp = refusal_fn = 0
    latencies: dict[str, list[float]] = {}

    for item in questions:
        gold = item.get("gold_url")
        query_vector = pipeline.embedder.encode([item["question"]])[0]
        vector_urls = [c.url for c, _ in pipeline.index.search(query_vector, pipeline.settings.retrieve_k)]
        reranked, _ = pipeline.retrieve(item["question"])
        answer = pipeline.ask(item["question"])
        for stage, ms in answer.timings_ms.items():
            latencies.setdefault(stage, []).append(ms)

        row = {"id": item["id"], "question": item["question"], "refused": answer.refused,
               "answer": answer.answer, "sources": [s.url for s in answer.sources]}
        if gold:
            vector_ranks.append(_rank_of(vector_urls, gold))
            reranked_ranks.append(_rank_of([c.url for c, _ in reranked], gold))
            ok = not answer.refused and fold(item["gold_phrase"]) in fold(answer.answer)
            supported += ok
            row.update(gold_url=gold, rank_after_rerank=reranked_ranks[-1], supported=ok)
            if answer.refused:
                refusal_fp += 1
        else:
            if answer.refused:
                refusal_tp += 1
            else:
                refusal_fn += 1
        valid += citations_valid(answer.answer, len(answer.sources))
        rows.append(row)

    answerable = len(vector_ranks)
    report = {
        "mode": pipeline.settings.mode,
        "embedder": pipeline.embedder.name,
        "generator": pipeline.generator.name,
        "questions": len(questions),
        "answerable": answerable,
        "unanswerable": len(questions) - answerable,
        "chunks_indexed": len(pipeline.index),
        "retrieval_vector_only": {"hit@1": _hits(vector_ranks, 1), "hit@3": _hits(vector_ranks, 3),
                                  "hit@5": _hits(vector_ranks, 5), "mrr": _mrr(vector_ranks)},
        "retrieval_after_rerank": {"hit@1": _hits(reranked_ranks, 1), "hit@3": _hits(reranked_ranks, 3),
                                   "hit@5": _hits(reranked_ranks, 5), "mrr": _mrr(reranked_ranks)},
        "answer_support": supported / answerable if answerable else 0.0,
        "citation_validity": valid / len(questions) if questions else 0.0,
        "refusal": {
            "precision": refusal_tp / (refusal_tp + refusal_fp) if refusal_tp + refusal_fp else 0.0,
            "recall": refusal_tp / (refusal_tp + refusal_fn) if refusal_tp + refusal_fn else 0.0,
            "false_refusals": refusal_fp,
        },
        "latency_ms": {stage: {"median": round(statistics.median(v), 2),
                               "p95": round(sorted(v)[max(0, int(0.95 * len(v)) - 1)], 2)}
                       for stage, v in latencies.items()},
    }
    report = json.loads(json.dumps(report), parse_float=lambda x: round(float(x), 3))
    report["per_question"] = rows
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the assistant on a labelled question set")
    parser.add_argument("--questions", type=Path, default=ROOT / "data" / "eval" / "questions.jsonl")
    parser.add_argument("--output", type=Path, default=None, help="write the JSON report here")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    configure_logging(settings.log_level)
    report = evaluate(RAGPipeline.from_settings(settings), load_questions(args.questions))
    summary = {k: v for k, v in report.items() if k != "per_question"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
