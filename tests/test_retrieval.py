import numpy as np

from uniassist.embeddings import HashingEmbedder
from uniassist.index import VectorIndex
from uniassist.ingest.chunking import Chunk
from uniassist.rerank import LexicalReranker
from uniassist.text import content_stems, fold


def _chunks():
    texts = ["La bibliothèque ouvre à 8 h.", "Le restaurant universitaire sert le déjeuner.",
             "Les examens ont lieu en décembre."]
    return [Chunk(f"d{i}#0", f"d{i}", f"https://u.example/{i}", f"T{i}", 0, t) for i, t in enumerate(texts)]


def test_fold_and_stems():
    assert fold("Élève à l'Université") == "eleve a l'universite"
    assert content_stems("Les inscriptions à l'université") == ["inscr", "unive"]
    assert content_stems("notes") == content_stems("note")


def test_embeddings_are_normalised_and_deterministic():
    embedder = HashingEmbedder()
    a = embedder.encode(["bibliothèque", "examens"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.array_equal(a, embedder.encode(["bibliothèque", "examens"]))


def test_numpy_index_search_and_roundtrip(tmp_path):
    chunks, embedder = _chunks(), HashingEmbedder()
    index = VectorIndex(embedder.encode([c.text for c in chunks]), chunks, embedder.name, use_faiss=False)
    hits = index.search(embedder.encode(["horaires de la bibliothèque"])[0], k=2)
    assert hits[0][0].chunk_id == "d0#0" and hits[0][1] >= hits[1][1]
    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path, expected_embedder=embedder.name)
    assert len(loaded) == 3 and loaded.chunks[2].text == chunks[2].text


def test_index_rejects_other_embedder(tmp_path):
    chunks, embedder = _chunks(), HashingEmbedder()
    VectorIndex(embedder.encode([c.text for c in chunks]), chunks, embedder.name, use_faiss=False).save(tmp_path)
    try:
        VectorIndex.load(tmp_path, expected_embedder="another-model")
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


def test_lexical_reranker_prefers_matching_chunk():
    chunks = _chunks()
    scores = LexicalReranker(chunks).score("Quand ont lieu les examens ?", chunks)
    assert scores.index(max(scores)) == 2
    assert all(0.0 <= s <= 1.0 for s in scores)
