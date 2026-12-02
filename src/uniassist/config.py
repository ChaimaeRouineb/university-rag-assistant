"""Configuration, read from environment variables (prefix ``UNIASSIST_``) with documented defaults.

Two modes:

* ``full`` - the architecture of the original project: multilingual sentence-transformers
  embeddings, FAISS, BGE cross-encoder reranker and Mistral-7B-Instruct.
* ``lite`` - the same pipeline with lightweight stand-ins (hashing embeddings, NumPy index,
  lexical reranker, extractive answers). Runs on any laptop or CI runner without downloads.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default):
    raw = os.getenv(f"UNIASSIST_{name.upper()}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, Path):
        return Path(raw)
    return raw


@dataclass(frozen=True)
class Settings:
    mode: str = "lite"  # "lite" or "full"

    # Data and index locations
    corpus_path: Path = ROOT / "data" / "sample_pages" / "pages.jsonl"
    index_dir: Path = ROOT / "artifacts" / "index"

    # Chunking (original project: 500 / 80)
    chunk_size: int = 500
    chunk_overlap: int = 80

    # Retrieval funnel (original project: 50 -> rerank -> 25 -> 3-5 chunks to the LLM)
    retrieve_k: int = 50
    rerank_k: int = 25
    context_k: int = 4
    # Refuse when the best reranked chunk scores below this. 0.4 suits the lite lexical reranker
    # (share of the question's weighted content words found); recalibrate for the BGE reranker.
    min_rerank_score: float = 0.4

    # Models used in full mode
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    reranker_model: str = "BAAI/bge-reranker-base"
    llm_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    llm_max_new_tokens: int = 300
    llm_temperature: float = 0.1

    log_level: str = "INFO"

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        values = {}
        for f in fields(cls):
            if f.name == "extra":
                continue
            default = f.default
            values[f.name] = _env(f.name, default)
        values.update(overrides)
        settings = cls(**values)
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.mode not in {"lite", "full"}:
            raise ValueError("UNIASSIST_MODE must be 'lite' or 'full'")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        if not 1 <= self.context_k <= self.rerank_k <= self.retrieve_k:
            raise ValueError("Expected 1 <= context_k <= rerank_k <= retrieve_k")
