from uniassist.generate import REFUSAL, ExtractiveGenerator, citations_valid, cited_sources
from uniassist.ingest.chunking import Chunk

BASE = "https://www.universite-exemple.example"


def test_answer_cites_the_right_page(pipeline):
    answer = pipeline.ask("Quels sont les horaires de la bibliothèque ?")
    assert not answer.refused
    assert answer.sources[0].url == f"{BASE}/vie-etudiante/bibliotheque"
    assert "8 h à 22 h" in answer.answer
    assert answer.cited and citations_valid(answer.answer, len(answer.sources))


def test_out_of_scope_question_is_refused(pipeline):
    answer = pipeline.ask("Quel est le salaire d'un maître de conférences ?")
    assert answer.refused and answer.answer == REFUSAL and answer.sources == []


def test_funnel_sizes(pipeline, settings):
    reranked, timings = pipeline.retrieve("inscription administrative")
    assert len(reranked) <= settings.rerank_k
    assert set(timings) == {"retrieve", "rerank"}
    answer = pipeline.ask("inscription administrative")
    assert 1 <= len(answer.sources) <= settings.context_k
    assert answer.timings_ms["total"] >= 0


def test_empty_question_rejected(pipeline):
    try:
        pipeline.ask("   ")
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


def test_citation_helpers():
    assert cited_sources("A [Source 2] B [Source 1] C [Source 2]") == [1, 2]
    assert citations_valid("x [Source 3]", 3) and not citations_valid("x [Source 4]", 3)


def test_extractive_generator_without_overlap_refuses():
    chunk = Chunk("d#0", "d", "u", "t", 0, "Le restaurant ouvre à midi.")
    assert ExtractiveGenerator().generate("piscine olympique", [chunk]) == REFUSAL
