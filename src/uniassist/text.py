"""Small text utilities shared by the lite components (French + English)."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = {
    # French
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou", "a", "au", "aux", "en",
    "dans", "sur", "pour", "par", "avec", "sans", "que", "qui", "quoi", "quel", "quelle", "quels",
    "quelles", "est", "sont", "etre", "ai", "as", "avez", "ont", "il", "elle", "ils", "elles", "on",
    "je", "tu", "nous", "vous", "me", "te", "se", "ce", "cet", "cette", "ces", "mon", "ma", "mes",
    "ton", "ta", "tes", "son", "sa", "ses", "notre", "votre", "leur", "leurs", "ne", "pas", "plus",
    "y", "si", "comment", "combien", "quand", "est-ce", "faut", "peut", "peux", "dois", "doit",
    "puis", "j", "s", "n", "c", "qu", "m", "t", "lors", "jusqu", "passe", "apres", "avant",
    # English
    "the", "an", "of", "to", "in", "for", "and", "or", "is", "are", "be", "do", "does", "how",
    "what", "when", "where", "which", "who", "can", "i", "my", "you", "your", "it", "at", "with",
}

_TOKEN = re.compile(r"[a-z0-9]+")


def fold(text: str) -> str:
    """Lowercase and strip accents (é -> e) so French queries match regardless of diacritics."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(fold(text))


def content_stems(text: str, prefix: int = 5) -> list[str]:
    """Content words cut to a 5-character prefix: a crude, language-agnostic stemmer
    ("inscriptions", "inscrire" -> "inscr")."""
    out = []
    for t in tokens(text):
        if t in STOPWORDS or (len(t) < 2 and not t.isdigit()):
            continue
        if len(t) > 3 and t[-1] in "sx" and not t.isdigit():
            t = t[:-1]  # plural: notes -> note, bureaux -> bureau
        out.append(t[:prefix])
    return out


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9«\"(])")


def sentences(text: str) -> list[str]:
    parts = []
    for block in text.split("\n"):
        parts.extend(s.strip() for s in _SENTENCE.split(block) if s.strip())
    return parts
