"""FastAPI service.

Run: ``uvicorn uniassist.api:app --port 8000`` (``UNIASSIST_MODE=lite`` by default).

Endpoints
* ``GET /health``  - status, mode and number of indexed chunks
* ``POST /ask``    - ``{"question": "..."}`` -> answer, cited sources and per-stage timings
* ``GET /stats``   - index and model settings
"""

from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .logging_setup import configure_logging
from .pipeline import RAGPipeline

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class SourceOut(BaseModel):
    number: int
    url: str
    title: str
    excerpt: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    sources: list[SourceOut]
    cited: list[int]
    timings_ms: dict[str, float]


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    return RAGPipeline.from_settings(settings)


app = FastAPI(title="University RAG assistant", version=__version__)


@app.get("/health")
def health(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    return {"status": "ok", "mode": pipeline.settings.mode, "chunks": len(pipeline.index)}


@app.get("/stats")
def stats(pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    s = pipeline.settings
    return {
        "mode": s.mode,
        "chunks": len(pipeline.index),
        "pages": len({c.url for c in pipeline.index.chunks}),
        "index_backend": pipeline.index.backend,
        "embedder": pipeline.embedder.name,
        "generator": pipeline.generator.name,
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "retrieve_k": s.retrieve_k,
        "rerank_k": s.rerank_k,
        "context_k": s.context_k,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)) -> dict:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Empty question")
    answer = pipeline.ask(question)
    log.info("question=%r refused=%s total_ms=%.1f", question[:80], answer.refused, answer.timings_ms["total"])
    return answer.to_dict()
