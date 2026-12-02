"""Embedding models. Both return L2-normalised float32 vectors, so inner product = cosine."""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

from .text import fold

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class HashingEmbedder:
    """Lite mode: hashed word and character n-gram features (no download, deterministic).

    Not a semantic model - it matches shared words and word pieces only. It stands in for the
    multilingual sentence-transformers model so the full pipeline can run on a CI runner.
    """

    def __init__(self, n_features: int = 2**14) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = f"hashing-{n_features}"
        self._words = HashingVectorizer(n_features=n_features, preprocessor=fold, ngram_range=(1, 2),
                                        alternate_sign=False, norm="l2")
        self._chars = HashingVectorizer(n_features=n_features, preprocessor=fold, analyzer="char_wb",
                                        ngram_range=(3, 5), alternate_sign=False, norm="l2")

    def encode(self, texts: list[str]) -> np.ndarray:
        dense = self._words.transform(texts).toarray() + self._chars.transform(texts).toarray()
        return _normalise(dense)


class SentenceTransformerEmbedder:
    """Full mode: paraphrase-multilingual-mpnet-base-v2 (768 dimensions), loaded on first use."""

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 32) -> None:
        self.name = model_name
        self._device = device
        self._batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("Loading embedding model %s", self.name)
            self._model = SentenceTransformer(self.name, device=self._device)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._load().encode(texts, batch_size=self._batch_size, convert_to_numpy=True,
                                      normalize_embeddings=True, show_progress_bar=len(texts) > 500)
        return vectors.astype(np.float32)
