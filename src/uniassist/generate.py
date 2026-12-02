"""Answer generation with numbered citations ([Source 1], [Source 2], ...).

* ``MistralGenerator`` (full mode): Mistral-7B-Instruct through Hugging Face transformers,
  loaded on first use, instructed to answer only from the numbered sources and cite them.
* ``ExtractiveGenerator`` (lite mode): no language model; returns the context sentences that
  best cover the question, each followed by its citation. Useful for tests and CI.
"""

from __future__ import annotations

import logging
import re
from typing import Protocol

from .ingest.chunking import Chunk
from .text import content_stems, sentences

log = logging.getLogger(__name__)

REFUSAL = ("Je n'ai pas trouvé cette information dans les pages indexées de l'université. "
           "Merci de contacter le service concerné.")

SYSTEM_PROMPT = (
    "Tu es l'assistant de l'université. Réponds uniquement à partir des sources numérotées "
    "fournies. Cite chaque information avec sa source sous la forme [Source n]. Si les sources ne "
    "contiennent pas la réponse, dis-le clairement sans inventer. Réponds dans la langue de la question."
)

_CITATION = re.compile(r"\[Source (\d+)\]")


class Generator(Protocol):
    name: str

    def generate(self, question: str, context: list[Chunk]) -> str: ...


def format_context(context: list[Chunk]) -> str:
    return "\n\n".join(f"[Source {i}] {c.title} ({c.url})\n{c.text}" for i, c in enumerate(context, 1))


def build_prompt(question: str, context: list[Chunk]) -> list[dict]:
    return [
        {"role": "user",
         "content": f"{SYSTEM_PROMPT}\n\nSources :\n{format_context(context)}\n\nQuestion : {question}"},
    ]


def cited_sources(answer: str) -> list[int]:
    return sorted({int(n) for n in _CITATION.findall(answer)})


def citations_valid(answer: str, n_sources: int) -> bool:
    """True when every [Source n] in the answer refers to a source that was actually provided."""
    return all(1 <= n <= n_sources for n in cited_sources(answer))


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, max_sentences: int = 3, idf: dict[str, float] | None = None) -> None:
        self.max_sentences = max_sentences
        self.idf = idf or {}

    def generate(self, question: str, context: list[Chunk]) -> str:
        """Pick the best-matching sentence plus the sentence that follows it (answers often
        come right after the sentence that repeats the question's words), then the next best
        sentence from another place, up to ``max_sentences``."""
        query = set(content_stems(question))
        scored = []
        for source_number, chunk in enumerate(context, start=1):
            chunk_sentences = sentences(chunk.text)
            for order, sentence in enumerate(chunk_sentences):
                # rarer question words weigh more (inverse document frequency from the corpus)
                overlap = sum(self.idf.get(s, 0.0 if self.idf else 1.0) for s in query & set(content_stems(sentence)))
                if overlap > 0:
                    scored.append((overlap, source_number, order, chunk_sentences))
        if not scored:
            return REFUSAL
        scored.sort(key=lambda c: (-c[0], c[1], c[2]))
        picked: list[tuple[int, int, str]] = []
        for _, source, order, chunk_sentences in scored:
            for position in (order, order + 1):
                if position < len(chunk_sentences) and len(picked) < self.max_sentences:
                    text = chunk_sentences[position]
                    if all(text != p[2] for p in picked):
                        picked.append((source, position, text))
            if len(picked) >= self.max_sentences:
                break
        picked.sort()
        return " ".join(f"{text} [Source {source}]" for source, _, text in picked)


class MistralGenerator:
    def __init__(self, model_name: str, max_new_tokens: int = 300, temperature: float = 0.1) -> None:
        self.name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            log.info("Loading %s (first call can take several minutes)", self.name)
            self._tokenizer = AutoTokenizer.from_pretrained(self.name)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self._model = AutoModelForCausalLM.from_pretrained(self.name, torch_dtype=dtype, device_map="auto")

    def generate(self, question: str, context: list[Chunk]) -> str:
        import torch

        self._load()
        inputs = self._tokenizer.apply_chat_template(build_prompt(question, context), add_generation_prompt=True,
                                                     return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            output = self._model.generate(inputs, max_new_tokens=self.max_new_tokens, do_sample=self.temperature > 0,
                                          temperature=max(self.temperature, 1e-5),
                                          pad_token_id=self._tokenizer.eos_token_id)
        answer = self._tokenizer.decode(output[0, inputs.shape[1]:], skip_special_tokens=True).strip()
        if not citations_valid(answer, len(context)):
            log.warning("Model cited a source that was not provided: %s", cited_sources(answer))
        return answer
