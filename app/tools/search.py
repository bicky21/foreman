"""search_docs: ranked keyword search over workspace documents, with file:line citations.

BM25 is the ranking function behind Lucene, Elasticsearch and OpenSearch. It
scores a chunk higher when it contains rare query words (IDF), many times
(TF, with diminishing returns via k1), and is not just long (length norm, b).
It is the "lexical" half of hybrid RAG; Phase 5 adds vector (semantic) search.

Documents are split into chunks: by heading for Markdown, by overlapping line
windows otherwise. Every hit carries its file and line range, so an agent can
cite sources and a reader can check them.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field

from app.tools.base import Risk, ToolFailure, ToolInput, ToolOutput, ToolSpec
from app.tools.files import looks_binary
from app.tools.workspace import SKIP_DIRS, Workspace, is_denied_name

TEXT_EXT = {".md", ".markdown", ".txt", ".rst", ".adoc", ".py", ".toml", ".yaml", ".yml", ".json", ".ini", ".cfg",
            ".sh", ".js", ".ts", ".go", ".rs", ".java", ".c", ".h", ".sql", ".log", ".csv", ".html"}
MAX_FILES, MAX_FILE_BYTES = 3000, 1_000_000
WINDOW, OVERLAP = 40, 10
K1, B = 1.5, 0.75
_TOKEN = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "i", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "where", "which", "who", "why", "will", "with", "you", "your", "do", "does", "can"])
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    file: str
    start: int  # 1-based line numbers, inclusive
    end: int
    heading: str | None
    text: str


def chunk_file(rel: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    if not lines:
        return []
    if rel.lower().endswith((".md", ".markdown")):
        chunks: list[Chunk] = []
        start, heading = 0, None
        for i, line in enumerate(lines):
            m = _HEADING.match(line)
            if m and i > start:
                chunks += _windows(rel, lines, start, i, heading)
            if m:
                start, heading = i, m.group(2)
        chunks += _windows(rel, lines, start, len(lines), heading)
        return chunks
    return _windows(rel, lines, 0, len(lines), None)


def _windows(rel: str, lines: list[str], lo: int, hi: int, heading: str | None) -> list[Chunk]:
    out: list[Chunk] = []
    i = lo
    while i < hi:
        j = min(i + WINDOW, hi)
        body = "\n".join(lines[i:j]).strip()
        if body:
            out.append(Chunk(rel, i + 1, j, heading, body))
        if j == hi:
            break
        i = j - OVERLAP
    return out


class Bm25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.tfs = [Counter(tokenize((c.heading or "") + "\n" + c.text)) for c in chunks]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int) -> list[tuple[float, Chunk]]:
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * self.lens[i] / (self.avg or 1)))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [(round(s, 3), self.chunks[i]) for s, i in scored[:k]]


class DocsSearcher:
    """Builds the index lazily and rebuilds only when files change (mtime + size signature)."""

    def __init__(self, ws: Workspace) -> None:
        self.ws = ws
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[tuple, Bm25Index]] = {}

    def _files(self, base: Path) -> list[Path]:
        found: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not is_denied_name(d))
            for name in sorted(filenames):
                p = Path(dirpath) / name
                if p.suffix.lower() in TEXT_EXT and not is_denied_name(name) and not p.is_symlink():
                    found.append(p)
                    if len(found) >= MAX_FILES:
                        return found
        return found

    def index_for(self, base: Path) -> Bm25Index:
        files = self._files(base)
        sig = tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files)
        key = str(base)
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] == sig:
                return hit[1]
        chunks: list[Chunk] = []
        for f in files:
            if f.stat().st_size > MAX_FILE_BYTES or looks_binary(f):
                continue
            chunks += chunk_file(self.ws.rel(f), f.read_text(encoding="utf-8", errors="replace"))
        index = Bm25Index(chunks)
        with self._lock:
            self._cache[key] = (sig, index)
        return index


class SearchInput(ToolInput):
    query: str = Field(min_length=2, max_length=300, description="Keywords or a question.")
    path: str = Field(".", description="Folder in the workspace to search (default: everything).")
    top_k: int = Field(5, ge=1, le=20)


class SearchHit(ToolOutput):
    citation: str  # "docs/setup.md:12-30"
    heading: str | None
    score: float
    snippet: str


class SearchOutput(ToolOutput):
    query: str
    chunks_searched: int
    hits: list[SearchHit]


def make_search_docs(ws: Workspace) -> ToolSpec[SearchInput, SearchOutput]:
    searcher = DocsSearcher(ws)

    def search_docs(inp: SearchInput) -> SearchOutput:
        base = ws.resolve(inp.path)
        if not base.is_dir():
            raise ToolFailure("not_a_directory", f"{inp.path!r} is not a folder.")
        index = searcher.index_for(base)
        hits = [
            SearchHit(citation=f"{c.file}:{c.start}-{c.end}", heading=c.heading, score=score,
                      snippet=c.text[:700] + (" ..." if len(c.text) > 700 else ""))
            for score, c in index.search(inp.query, inp.top_k)
        ]
        return SearchOutput(query=inp.query, chunks_searched=len(index.chunks), hits=hits)

    return ToolSpec(
        name="search_docs",
        description="Search workspace documents and code by keywords (BM25 ranking). Returns the best "
        "matching passages with citations like 'docs/setup.md:12-30'. Use read_file on a citation for more.",
        input_model=SearchInput,
        output_model=SearchOutput,
        func=search_docs,
        risk=Risk.READ_ONLY,
        timeout_s=30,
    )
