"""Local BM25 search over a folder of .md, .txt and .pdf knowledge files."""
from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from oncall_copilot.kb.base import Snippet

_SUFFIXES = {".md", ".txt", ".pdf"}
_HEADING = re.compile(r"^#{1,6}\s+(.*)$")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_TOKEN_SPLIT = re.compile(r"\W+")


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split(text.lower()) if t]


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _split_markdown(text: str) -> list[tuple[str, str]]:
    """Split on Markdown headings. Returns (section title, body) pairs."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            sections.append((match.group(1).strip(), [line]))
        else:
            sections[-1][1].append(line)
    return [(title, "\n".join(lines)) for title, lines in sections]


def _split_paragraphs(text: str) -> list[tuple[str, str]]:
    """Split on blank lines. Section title is the first line of each paragraph."""
    result = []
    for para in _PARAGRAPH_BREAK.split(text):
        para = para.strip()
        if para:
            result.append((para.splitlines()[0][:60], para))
    return result


class LocalBM25Source:
    """Indexes every supported file in `folder` once, at construction."""

    def __init__(self, folder: Path, min_score: float = 1.0, max_chars: int = 600) -> None:
        self._min_score = min_score
        self._max_chars = max_chars
        self._entries: list[tuple[str, str, str, str]] = []  # (id, doc, section, text)
        self._bm25: BM25Okapi | None = None
        self._index(Path(folder))

    def _index(self, folder: Path) -> None:
        if not folder.is_dir():
            return
        corpus: list[list[str]] = []
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _SUFFIXES:
                continue
            try:
                if path.suffix.lower() == ".pdf":
                    sections = _split_paragraphs(_read_pdf(path))
                elif path.suffix.lower() == ".md":
                    sections = _split_markdown(path.read_text(encoding="utf-8"))
                else:
                    sections = _split_paragraphs(path.read_text(encoding="utf-8"))
            except Exception:  # unreadable or corrupt file: skip it, keep the rest
                continue
            n = 0
            for title, body in sections:
                tokens = _tokenize(body)
                if not tokens:
                    continue
                self._entries.append((f"{path.stem}#{n}", path.stem, title, body.strip()))
                corpus.append(tokens)
                n += 1
        if corpus:
            self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 3) -> list[Snippet]:
        if self._bm25 is None:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[Snippet] = []
        for i in ranked:
            if len(results) >= k or scores[i] < self._min_score:
                break
            snippet_id, doc, section, text = self._entries[i]
            results.append(Snippet(
                id=snippet_id,
                doc=doc,
                section=section,
                text=text[:self._max_chars],
                score=float(scores[i]),
            ))
        return results
