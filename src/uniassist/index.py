"""Vector index: FAISS ``IndexFlatIP`` when faiss is installed, otherwise an exact NumPy search.

Vectors are normalised, so inner product is cosine similarity (as in the original project).
The index is saved together with the chunk metadata and the embedder name, and loading checks
that the same embedder is used at query time.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .ingest.chunking import Chunk

log = logging.getLogger(__name__)

try:  # pragma: no cover - depends on the environment
    import faiss
except ImportError:  # pragma: no cover
    faiss = None


class VectorIndex:
    def __init__(self, vectors: np.ndarray, chunks: list[Chunk], embedder_name: str,
                 use_faiss: bool | None = None) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("vectors and chunks must have the same length")
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.chunks = chunks
        self.embedder_name = embedder_name
        self.backend = "faiss" if (faiss is not None if use_faiss is None else use_faiss) else "numpy"
        self._faiss_index = None
        if self.backend == "faiss":
            self._faiss_index = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss_index.add(self.vectors)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        k = min(k, len(self.chunks))
        if k == 0:
            return []
        query = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        if self._faiss_index is not None:
            scores, ids = self._faiss_index.search(query, k)
            pairs = zip(ids[0], scores[0], strict=True)
        else:
            sims = self.vectors @ query[0]
            ids = np.argpartition(-sims, k - 1)[:k]
            ids = ids[np.argsort(-sims[ids])]
            pairs = ((i, sims[i]) for i in ids)
        return [(self.chunks[int(i)], float(s)) for i, s in pairs if i >= 0]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        meta = {"embedder": self.embedder_name, "count": len(self.chunks), "dim": int(self.vectors.shape[1])}
        (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log.info("Saved %d vectors to %s", len(self.chunks), directory)

    @classmethod
    def load(cls, directory: Path, expected_embedder: str | None = None) -> VectorIndex:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if expected_embedder and meta["embedder"] != expected_embedder:
            raise ValueError(f"Index was built with {meta['embedder']!r}, not {expected_embedder!r}; rebuild it.")
        vectors = np.load(directory / "vectors.npy")
        with (directory / "chunks.jsonl").open(encoding="utf-8") as handle:
            chunks = [Chunk(**json.loads(line)) for line in handle if line.strip()]
        return cls(vectors, chunks, meta["embedder"])
