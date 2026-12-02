"""Rerankers: BGE cross-encoder (full mode) or a lexical coverage scorer (lite mode)."""

from __future__ import annotations

import logging
import math
from typing import Protocol

from .ingest.chunking import Chunk
from .text import content_stems

log = logging.getLogger(__name__)


class Reranker(Protocol):
    def score(self, query: str, chunks: list[Chunk]) -> list[float]: ...


class LexicalReranker:
    """Lite mode: share of the question's content stems found in the chunk (title included),
    weighted by inverse document frequency so rare words count more. Score in [0, 1]."""

    def __init__(self, corpus: list[Chunk] | None = None) -> None:
        self._idf: dict[str, float] = {}
        if corpus:
            df: dict[str, int] = {}
            for chunk in corpus:
                for stem in set(content_stems(f"{chunk.title} {chunk.text}")):
                    df[stem] = df.get(stem, 0) + 1
            n = len(corpus)
            self._idf = {s: math.log(1 + n / c) for s, c in df.items()}
        self._default_idf = max(self._idf.values(), default=1.0)

    @property
    def idf(self) -> dict[str, float]:
        return dict(self._idf)

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        query_stems = set(content_stems(query))
        if not query_stems:
            return [0.0] * len(chunks)
        weights = {s: self._idf.get(s, self._default_idf) for s in query_stems}
        total = sum(weights.values())
        scores = []
        for chunk in chunks:
            present = set(content_stems(f"{chunk.title} {chunk.text}"))
            scores.append(sum(w for s, w in weights.items() if s in present) / total)
        return scores


class CrossEncoderReranker:
    """Full mode: BAAI BGE reranker through sentence-transformers' CrossEncoder, loaded on first use.
    Raw logits are passed through a sigmoid so the refusal threshold is in [0, 1]."""

    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.model_name = model_name
        self._device = device
        self._model = None

    def score(self, query: str, chunks: list[Chunk]) -> list[float]:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("Loading reranker %s", self.model_name)
            self._model = CrossEncoder(self.model_name, device=self._device)
        logits = self._model.predict([(query, c.text) for c in chunks])
        return [1 / (1 + math.exp(-float(x))) for x in logits]
