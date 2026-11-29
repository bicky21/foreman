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

import hashlib
import math
import os
import re
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from app.tools.base import Risk, ToolFailure, ToolInput, ToolOutput, ToolSpec
from app.tools.files import looks_binary
from app.tools.workspace import SKIP_DIRS, Workspace, is_denied_name

if TYPE_CHECKING:
    from app.memory.vector_index import VectorIndex

TEXT_EXT = {".md", ".markdown", ".txt", ".rst", ".adoc", ".py", ".toml", ".yaml", ".yml", ".json", ".ini", ".cfg",
            ".sh", ".js", ".ts", ".go", ".rs", ".java", ".c", ".h", ".sql", ".log", ".csv", ".html"}
MAX_FILES, MAX_FILE_BYTES = 3000, 1_000_000
WINDOW, OVERLAP = 40, 10
K1, B = 1.5, 0.75
# Words with inner apostrophes stay whole: "won't" must not become "won" + "t" (a live
# query "who won the world cup" matched docs that said "won't").
_TOKEN = re.compile(r"[a-z0-9_]+(?:['\u2019][a-z]+)*")
_STOP = frozenset(["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how", "i", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "where", "which", "who", "why", "will", "with", "you", "your", "do", "does", "can"])
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _stem(t: str) -> str:
    """Minimal plural folding so "versions" matches "version" (applied to index and query alike)."""
    if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower())
            if t not in _STOP and len(t) > 1 and "'" not in t and "\u2019" not in t]


def min_terms_to_match(n_terms: int) -> int:
    """Keyword evidence threshold: 1 of 1-2 query terms, at least 2 of 3+.

    BM25 gives a score to ANY chunk sharing one word with the query, so a 4-word question
    "matched" a chunk on a single common word. Two shared terms is much stronger evidence;
    single-term queries (an identifier like scan_secrets) still work.
    """
    return 1 if n_terms <= 2 else 2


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

    def search(self, query: str, k: int, min_match: int | None = None) -> list[tuple[float, Chunk]]:
        terms = list(dict.fromkeys(tokenize(query)))  # unique, order kept
        if not terms or not self.chunks:
            return []
        need = min_terms_to_match(len(terms)) if min_match is None else min_match
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            matched = 0
            for t in terms:
                f = tf.get(t)
                if f:
                    matched += 1
                    s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * self.lens[i] / (self.avg or 1)))
            if s > 0 and matched >= need:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [(round(s, 3), self.chunks[i]) for s, i in scored[:k]]


class DocsSearcher:
    """Chunks workspace files once per change (mtime + size) and builds BM25 indexes per folder."""

    def __init__(self, ws: Workspace) -> None:
        self.ws = ws
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[tuple, Bm25Index]] = {}
        self._chunked: dict[str, tuple[tuple[int, int], str, list[Chunk]]] = {}  # rel -> (sig, sha, chunks)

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

    def chunked(self, base: Path) -> dict[str, tuple[str, list[Chunk]]]:
        """rel path -> (content sha256, chunks) for every indexable file under base."""
        out: dict[str, tuple[str, list[Chunk]]] = {}
        for f in self._files(base):
            st = f.stat()
            if st.st_size > MAX_FILE_BYTES:
                continue
            rel, sig = self.ws.rel(f), (st.st_mtime_ns, st.st_size)
            hit = self._chunked.get(rel)
            if hit and hit[0] == sig:
                out[rel] = (hit[1], hit[2])
                continue
            if looks_binary(f):
                continue
            data = f.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            chunks = chunk_file(rel, data.decode("utf-8", errors="replace"))
            self._chunked[rel] = (sig, sha, chunks)
            out[rel] = (sha, chunks)
        return out

    def index_for(self, base: Path) -> Bm25Index:
        files = self.chunked(base)
        sig = tuple((rel, sha) for rel, (sha, _) in sorted(files.items()))
        key = str(base)
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] == sig:
                return hit[1]
        index = Bm25Index([c for _, chunks in files.values() for c in chunks])
        with self._lock:
            self._cache[key] = (sig, index)
        return index


class SearchInput(ToolInput):
    query: str = Field(min_length=2, max_length=300, description="Keywords or a question.")
    path: str = Field(".", description="Folder in the workspace to search (default: everything).")
    # Capped at 10: in a live run top_k=20 returned 12.5K chars in ONE result, which on a
    # free tier (8K tokens/minute) made every following step wait ~30 s for the rate limit.
    top_k: int = Field(5, ge=1, le=10)
    mode: Literal["hybrid", "keyword", "semantic"] = Field(
        "hybrid", description="hybrid = keywords + meaning (best default); keyword = exact terms, names, "
        "error codes; semantic = meaning only, when the wording may differ.")


class SearchHit(ToolOutput):
    citation: str  # "docs/setup.md:12-30"
    heading: str | None
    score: float
    matched_by: list[str]  # ["keyword"], ["semantic"] or both
    semantic_distance: float | None = None  # cosine distance when found semantically (lower = closer)
    snippet: str


class SearchOutput(ToolOutput):
    query: str
    mode_used: str
    chunks_searched: int
    hits: list[SearchHit]
    note: str | None = None  # e.g. "semantic search unavailable", "index still building"


VectorFactory = Callable[[], "VectorIndex | None"]
CANDIDATES = 20  # how many hits each method contributes before fusion
SNIPPET_CHARS = 450  # enough to judge relevance; read_file on the citation gives the full passage


def make_search_docs(
    ws: Workspace, vector_factory: VectorFactory | None = None, max_distance: float = 0.46,
) -> ToolSpec[SearchInput, SearchOutput]:
    searcher = DocsSearcher(ws)
    holder: dict[str, VectorIndex | None] = {}
    init_lock = threading.Lock()

    def vector_index() -> VectorIndex | None:
        with init_lock:
            if "v" not in holder:
                holder["v"] = vector_factory() if vector_factory else None
            return holder["v"]

    def search_docs(inp: SearchInput) -> SearchOutput:
        base = ws.resolve(inp.path)
        if not base.is_dir():
            raise ToolFailure("not_a_directory", f"{inp.path!r} is not a folder.")
        prefix = "" if base == ws.root else ws.rel(base) + "/"
        bm25 = searcher.index_for(base)
        by_key: dict[str, Chunk] = {}
        lists: dict[str, list[tuple[str, int]]] = {}
        note: str | None = None
        distances: dict[str, float] = {}

        if inp.mode in ("hybrid", "keyword"):
            ranked = bm25.search(inp.query, CANDIDATES)
            lists["keyword"] = [(_key(c), r) for r, (_, c) in enumerate(ranked, 1)]
            by_key.update({_key(c): c for _, c in ranked})

        if inp.mode in ("hybrid", "semantic"):
            vi = vector_index()
            if vi is None:
                note = "semantic search is not configured (FOREMAN_EMBED_MODEL empty): keyword results only"
            else:
                try:
                    report = vi.sync(searcher.chunked(ws.root))
                    vhits = [h for h in vi.search(inp.query, CANDIDATES, prefix) if h.distance <= max_distance]
                    distances.update({_key(h.chunk): h.distance for h in vhits})
                    lists["semantic"] = [(_key(h.chunk), r) for r, h in enumerate(vhits, 1)]
                    by_key.update({_key(h.chunk): h.chunk for h in vhits})
                    if report.pending:
                        note = (f"semantic index still building: {report.pending} of {report.chunks_total} chunks "
                                "not embedded yet; results may be incomplete (run scripts/index_docs.py)")
                except Exception as exc:  # Ollama down, model not pulled...: degrade, don't fail
                    note = f"semantic search unavailable ({type(exc).__name__}): keyword results only"
            if "semantic" not in lists and inp.mode == "semantic":  # asked for meaning, got nothing: use words
                ranked = bm25.search(inp.query, CANDIDATES)
                lists["keyword"] = [(_key(c), r) for r, (_, c) in enumerate(ranked, 1)]
                by_key.update({_key(c): c for _, c in ranked})

        fused = reciprocal_rank_fusion(*lists.values())
        top = sorted(fused.items(), key=lambda kv: -kv[1])[: inp.top_k]
        hits = []
        for key, score in top:
            c = by_key[key]
            hits.append(SearchHit(
                citation=key, heading=c.heading, score=round(score, 5),
                matched_by=[name for name, ranking in lists.items() if any(k == key for k, _ in ranking)],
                semantic_distance=distances.get(key),
                snippet=c.text[:SNIPPET_CHARS] + (" ..." if len(c.text) > SNIPPET_CHARS else ""),
            ))
        return SearchOutput(query=inp.query, mode_used="+".join(lists) or "none",
                            chunks_searched=len(bm25.chunks), hits=hits, note=note)

    return ToolSpec(
        name="search_docs",
        description="Search workspace documents and code. Default 'hybrid' combines keyword ranking (BM25: exact "
        "terms, names, error codes) with semantic search (embeddings: same meaning, different words), fused by rank. "
        "Returns passages with citations like 'docs/setup.md:12-30'; use read_file on a citation for more.",
        input_model=SearchInput,
        output_model=SearchOutput,
        func=search_docs,
        risk=Risk.READ_ONLY,
        timeout_s=90,  # the first semantic index build embeds up to 256 chunks per call
    )


def reciprocal_rank_fusion(*rankings: list[tuple[str, int]], k: int = 60) -> dict[str, float]:
    """RRF: score(doc) = sum over rankings of 1 / (k + rank).

    Fusing by RANK, not raw score, is the trick: BM25 scores (0..30) and cosine distances
    (0..2) aren't comparable, but "3rd best in both lists" is. k=60 (from the original
    paper) stops one list's top hit from dominating. Used by Elasticsearch, OpenSearch, Vespa.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for key, rank in ranking:
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores


def _key(c: Chunk) -> str:
    return f"{c.file}:{c.start}-{c.end}"
