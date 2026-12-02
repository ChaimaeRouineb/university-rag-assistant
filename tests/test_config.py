import pytest

from uniassist.config import Settings


def test_defaults_match_original_project():
    s = Settings.from_env()
    assert (s.chunk_size, s.chunk_overlap, s.retrieve_k, s.rerank_k) == (500, 80, 50, 25)
    assert 3 <= s.context_k <= 5
    assert s.embedding_model.endswith("paraphrase-multilingual-mpnet-base-v2")


def test_environment_override(monkeypatch):
    monkeypatch.setenv("UNIASSIST_CHUNK_SIZE", "300")
    monkeypatch.setenv("UNIASSIST_MODE", "full")
    s = Settings.from_env()
    assert s.chunk_size == 300 and s.mode == "full"


@pytest.mark.parametrize("overrides", [{"mode": "medium"}, {"chunk_overlap": 600}, {"context_k": 30}])
def test_invalid_settings(overrides):
    with pytest.raises(ValueError):
        Settings.from_env(**overrides)
