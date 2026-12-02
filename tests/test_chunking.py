import pytest

from uniassist.ingest.chunking import chunk_document, split_text

TEXT = " ".join(f"Phrase numéro {i} sur la vie étudiante à l'université." for i in range(60))


def test_chunks_respect_size():
    chunks = split_text(TEXT, chunk_size=500, chunk_overlap=80)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)


def test_consecutive_chunks_overlap():
    chunks = split_text(TEXT, chunk_size=200, chunk_overlap=60)
    for previous, current in zip(chunks, chunks[1:], strict=False):
        head = current[:30]
        assert head in previous, "the start of a chunk should repeat the end of the previous one"


def test_no_text_is_lost():
    chunks = split_text(TEXT, chunk_size=200, chunk_overlap=0)
    assert "".join(chunks).replace(" ", "") == TEXT.replace(" ", "")


def test_short_text_single_chunk_and_empty():
    assert split_text("Court.", 500, 80) == ["Court."]
    assert split_text("   ", 500, 80) == []


def test_long_word_is_cut():
    chunks = split_text("a" * 1200, chunk_size=500, chunk_overlap=0)
    assert [len(c) for c in chunks] == [500, 500, 200]


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=100, chunk_overlap=100)


def test_chunk_ids_and_metadata():
    chunks = chunk_document("doc1", "https://x.example/p", "Titre", TEXT, 300, 50)
    assert [c.chunk_id for c in chunks[:2]] == ["doc1#0", "doc1#1"]
    assert all(c.url == "https://x.example/p" and c.title == "Titre" for c in chunks)
