"""Load and clean pages.

Accepted inputs:
* JSONL produced by the crawler: one ``{"url", "title", "text"}`` or ``{"url", "title", "html"}`` per line
* a folder of ``.html`` / ``.md`` / ``.txt`` files (the file path is used as the source URL)
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

log = logging.getLogger(__name__)

_SKIP_TAGS = {"script", "style", "nav", "footer", "header", "noscript", "form", "svg"}
_BLOCK_TAGS = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article"}


@dataclass(frozen=True)
class Page:
    doc_id: str
    url: str
    title: str
    text: str


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, text) with navigation, scripts and styles removed."""
    parser = _TextExtractor()
    parser.feed(html)
    return parser.title.strip(), clean_text("".join(parser.parts))


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _doc_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def load_jsonl(path: Path) -> list[Page]:
    pages: list[Page] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                log.warning("Skipping invalid JSON on line %d of %s", number, path)
                continue
            url = record.get("url") or f"{path.name}#{number}"
            title = record.get("title", "")
            if "html" in record:
                parsed_title, text = html_to_text(record["html"])
                title = title or parsed_title
            else:
                text = clean_text(record.get("text", ""))
            if text:
                pages.append(Page(_doc_id(url), url, title.strip(), text))
    return pages


def load_folder(folder: Path) -> list[Page]:
    pages: list[Page] = []
    for path in sorted(folder.rglob("*")):
        suffix = path.suffix.lower()
        if suffix not in {".html", ".htm", ".md", ".txt"}:
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        title, text = html_to_text(raw) if suffix in {".html", ".htm"} else (path.stem, clean_text(raw))
        if text:
            url = path.as_posix()
            pages.append(Page(_doc_id(url), url, title or path.stem, text))
    return pages


def deduplicate(pages: list[Page]) -> list[Page]:
    """Drop pages whose cleaned text is identical (common with crawled duplicate URLs)."""
    seen: set[str] = set()
    unique = []
    for page in pages:
        key = hashlib.sha1(page.text.encode("utf-8")).hexdigest()
        if key not in seen:
            seen.add(key)
            unique.append(page)
    return unique


def load_corpus(path: Path) -> list[Page]:
    pages = load_folder(path) if path.is_dir() else load_jsonl(path)
    unique = deduplicate(pages)
    log.info("Loaded %d pages (%d duplicates removed) from %s", len(unique), len(pages) - len(unique), path)
    return unique
