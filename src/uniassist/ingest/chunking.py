"""Recursive character splitting (chunk_size=500, chunk_overlap=80 by default).

Same behaviour as LangChain's ``RecursiveCharacterTextSplitter``, implemented without the
dependency: split on paragraphs, then lines, then sentences, then words, and only cut inside
a word as a last resort. Consecutive chunks share up to ``overlap`` characters so that a fact
falling on a boundary is still found whole in at least one chunk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

SEPARATORS = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    url: str
    title: str
    position: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split(text: str, separators: tuple[str, ...], size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    separator, rest = separators[0], separators[1:]
    if separator == "":
        return [text[i:i + size] for i in range(0, len(text), size)]
    pieces = text.split(separator)
    out: list[str] = []
    for i, piece in enumerate(pieces):
        piece = piece + (separator if i < len(pieces) - 1 and separator.strip() else "")
        if len(piece) > size:
            out.extend(_split(piece, rest, size))
        elif piece:
            out.append(piece)
    return out


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    pieces = _split(text, SEPARATORS, chunk_size)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece.strip()
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-chunk_overlap:] if chunk_overlap else ""
            if tail and " " in tail:
                tail = tail[tail.index(" ") + 1:]  # do not start a chunk mid-word
            current = f"{tail} {piece}".strip() if tail else piece.strip()
            if len(current) > chunk_size:
                current = piece.strip()
        else:
            current = piece.strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc_id: str, url: str, title: str, text: str, chunk_size: int = 500,
                   chunk_overlap: int = 80) -> list[Chunk]:
    return [
        Chunk(f"{doc_id}#{i}", doc_id, url, title, i, piece)
        for i, piece in enumerate(split_text(text, chunk_size, chunk_overlap))
    ]
