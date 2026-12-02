from pathlib import Path

from uniassist.evaluate import evaluate, load_questions

QUESTIONS = Path(__file__).resolve().parents[1] / "data" / "eval" / "questions.jsonl"


def test_evaluation_report_shape(pipeline):
    report = evaluate(pipeline, load_questions(QUESTIONS))
    assert report["questions"] == report["answerable"] + report["unanswerable"]
    for block in ("retrieval_vector_only", "retrieval_after_rerank"):
        assert 0 <= report[block]["hit@1"] <= report[block]["hit@3"] <= report[block]["hit@5"] <= 1
    assert report["citation_validity"] == 1.0
    assert len(report["per_question"]) == report["questions"]


def test_reranking_does_not_hurt_retrieval(pipeline):
    report = evaluate(pipeline, load_questions(QUESTIONS))
    assert report["retrieval_after_rerank"]["mrr"] >= report["retrieval_vector_only"]["mrr"]
