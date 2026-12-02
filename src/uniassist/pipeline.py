"""The retrieval funnel: embed -> top-50 vector search -> rerank -> keep 25 -> 3-5 chunks -> answer."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from .generate import REFUSAL, ExtractiveGenerator, Generator, MistralGenerator, cited_sources
from .index import VectorIndex
from .ingest.chunking import Chunk, chunk_document
from .ingest.loaders import load_corpus
from .rerank import CrossEncoderReranker, LexicalReranker, Reranker

log = logging.getLogger(__name__)


@dataclass
class Source:
    number: int
    url: str
    title: str
    excerpt: str
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    sources: list[Source]
    cited: list[int]
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "refused": self.refused,
            "sources": [s.__dict__ for s in self.sources],
            "cited": self.cited,
            "timings_ms": self.timings_ms,
        }


def make_embedder(settings: Settings) -> Embedder:
    return SentenceTransformerEmbedder(settings.embedding_model) if settings.mode == "full" else HashingEmbedder()


def build_chunks(settings: Settings, corpus_path: Path | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in load_corpus(corpus_path or settings.corpus_path):
        chunks.extend(chunk_document(page.doc_id, page.url, page.title, page.text,
                                     settings.chunk_size, settings.chunk_overlap))
    return chunks


def build_index(settings: Settings, corpus_path: Path | None = None, embedder: Embedder | None = None) -> VectorIndex:
    embedder = embedder or make_embedder(settings)
    chunks = build_chunks(settings, corpus_path)
    if not chunks:
        raise ValueError("No text found in the corpus")
    vectors = embedder.encode([f"{c.title}\n{c.text}" for c in chunks])
    log.info("Embedded %d chunks with %s", len(chunks), embedder.name)
    return VectorIndex(vectors, chunks, embedder.name)


class RAGPipeline:
    def __init__(self, settings: Settings, index: VectorIndex, embedder: Embedder, reranker: Reranker,
                 generator: Generator) -> None:
        self.settings = settings
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.generator = generator

    @classmethod
    def from_settings(cls, settings: Settings, index: VectorIndex | None = None) -> RAGPipeline:
        embedder = make_embedder(settings)
        if index is None:
            if (settings.index_dir / "meta.json").exists():
                index = VectorIndex.load(settings.index_dir, expected_embedder=embedder.name)
            else:
                log.info("No saved index in %s, building one from %s", settings.index_dir, settings.corpus_path)
                index = build_index(settings, embedder=embedder)
        if settings.mode == "full":
            reranker: Reranker = CrossEncoderReranker(settings.reranker_model)
            generator: Generator = MistralGenerator(settings.llm_model, settings.llm_max_new_tokens,
                                                    settings.llm_temperature)
        else:
            reranker = LexicalReranker(index.chunks)
            generator = ExtractiveGenerator(idf=reranker.idf)
        return cls(settings, index, embedder, reranker, generator)

    def retrieve(self, question: str) -> tuple[list[tuple[Chunk, float]], dict[str, float]]:
        """Return the reranked candidates (best first) and stage timings."""
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        query_vector = self.embedder.encode([question])[0]
        candidates = self.index.search(query_vector, self.settings.retrieve_k)
        timings["retrieve"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        chunks = [c for c, _ in candidates]
        rerank_scores = self.reranker.score(question, chunks) if chunks else []
        # ties on the rerank score are broken by the vector similarity
        vector_scores = [s for _, s in candidates]
        ranked = sorted(zip(chunks, rerank_scores, vector_scores, strict=True), key=lambda x: (-x[1], -x[2]))
        timings["rerank"] = (time.perf_counter() - t1) * 1000
        return [(c, r) for c, r, _ in ranked[: self.settings.rerank_k]], timings

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Empty question")
        reranked, timings = self.retrieve(question)
        context = self._select_context(reranked)

        t2 = time.perf_counter()
        best = reranked[0][1] if reranked else 0.0
        refused = best < self.settings.min_rerank_score or not context
        text = REFUSAL if refused else self.generator.generate(question, [c for c, _ in context])
        refused = refused or text == REFUSAL
        timings["generate"] = (time.perf_counter() - t2) * 1000
        timings["total"] = sum(timings.values())

        sources = [] if refused else [
            Source(i, c.url, c.title, c.text[:300], round(score, 4)) for i, (c, score) in enumerate(context, 1)
        ]
        return Answer(question, text, refused, sources, [] if refused else cited_sources(text),
                      {k: round(v, 2) for k, v in timings.items()})

    def _select_context(self, reranked: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
        """Keep up to ``context_k`` chunks, skipping exact duplicates and chunks far below the best."""
        if not reranked:
            return []
        best = reranked[0][1]
        context, seen = [], set()
        for chunk, score in reranked:
            if chunk.text in seen or score < 0.5 * best:
                continue
            seen.add(chunk.text)
            context.append((chunk, score))
            if len(context) == self.settings.context_k:
                break
        return context
