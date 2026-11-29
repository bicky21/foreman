"""Semantic (vector) index of workspace chunks, stored in SQLite with sqlite-vec.

Why vectors: BM25 matches WORDS. "RAM usage" never finds a passage that only says
"memory consumption". An embedding model maps text to a point in a ~768-dim space
where texts with similar MEANING land close together; we compare by cosine distance.

Production details handled here:
  * Incremental: a file is re-chunked and re-embedded only when its content hash changes;
    deleted files are dropped from the index.
  * Embedding cache keyed by sha256(model + text): renaming/moving a file costs nothing,
    and switching models can't silently mix vectors from two models.
  * Per-call budget: at most `max_new_chunks` are embedded per call, so a big first index
    can't blow a tool timeout. The caller reports "index still building" instead.
  * sqlite-vec if the Python build can load SQLite extensions, else an exact pure-Python
    scan (same results, fine for a few thousand chunks).
  * nomic-embed-text needs task prefixes ("search_document: " / "search_query: ").
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
import struct
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.tools.search import Chunk, reciprocal_rank_fusion  # noqa: F401 - re-exported

SCHEMA_VERSION = 1


class Embedder(Protocol):
    model: str
    dims: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Local embeddings through Ollama (default: nomic-embed-text, 768 dims)."""

    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434",
                 dims: int = 768, timeout_s: float = 60.0) -> None:
        from langchain_ollama import OllamaEmbeddings

        self.model, self.dims = model, dims
        self._emb = OllamaEmbeddings(model=model, base_url=base_url, client_kwargs={"timeout": timeout_s})
        self._prefix = "nomic" in model  # nomic models are trained with task prefixes

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._prefix:
            texts = [f"search_document: {t}" for t in texts]
        return self._emb.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._emb.embed_query(f"search_query: {text}" if self._prefix else text)


def _pack(v: Sequence[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


def _unpack(b: bytes) -> list[float]:
    return list(struct.unpack(f"{len(b) // 4}f", b))


def _normalise(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


@dataclass(frozen=True)
class VectorHit:
    chunk: Chunk
    distance: float  # cosine distance: 0 = same direction, 1 = unrelated, 2 = opposite


@dataclass(frozen=True)
class SyncReport:
    files_indexed: int
    chunks_total: int
    chunks_embedded_now: int
    pending: int  # chunks still waiting for an embedding (budget reached)
    backend: str


class VectorIndex:
    def __init__(self, db_path: Path, embedder: Embedder) -> None:
        self.embedder = embedder
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        self.backend = self._load_vec()
        self._setup()

    def _load_vec(self) -> str:
        try:
            import sqlite_vec

            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
            self.conn.enable_load_extension(False)
            return "sqlite-vec"
        except (AttributeError, sqlite3.OperationalError, ImportError):
            return "python"  # e.g. a Python build compiled without extension loading

    def _setup(self) -> None:
        c, m, d = self.conn, self.embedder.model, self.embedder.dims
        c.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY, path TEXT NOT NULL, start INTEGER, end INTEGER,
                heading TEXT, text TEXT NOT NULL, text_sha TEXT NOT NULL, embedded INTEGER DEFAULT 0);
            CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
            CREATE TABLE IF NOT EXISTS emb_cache (key TEXT PRIMARY KEY, vec BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS vectors (chunk_id INTEGER PRIMARY KEY, vec BLOB NOT NULL);
        """)
        if self.backend == "sqlite-vec":
            c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{d}] distance_metric=cosine)")
        # Vectors from different models live in different spaces: never mix them.
        row = c.execute("SELECT value FROM meta WHERE key='model'").fetchone()
        if row and row[0] != f"{m}:{d}:{SCHEMA_VERSION}":
            self._reset()
        c.execute("INSERT OR REPLACE INTO meta VALUES ('model', ?)", (f"{m}:{d}:{SCHEMA_VERSION}",))
        c.commit()

    def _reset(self) -> None:
        self.conn.executescript("DELETE FROM files; DELETE FROM chunks; DELETE FROM vectors;")
        if self.backend == "sqlite-vec":
            self.conn.execute("DELETE FROM vec_chunks")

    def close(self) -> None:
        self.conn.close()

    # --- indexing -------------------------------------------------------------

    def sync(self, files: dict[str, tuple[str, list[Chunk]]], max_new_chunks: int = 256) -> SyncReport:
        """files: rel_path -> (content sha256, chunks). Returns what was done and what is pending."""
        with self._lock:
            c = self.conn
            known = dict(c.execute("SELECT path, sha FROM files").fetchall())
            for gone in set(known) - set(files):
                self._drop_file(gone)
            for path, (sha, chunks) in files.items():
                if known.get(path) == sha:
                    continue
                self._drop_file(path)
                c.execute("INSERT INTO files VALUES (?, ?)", (path, sha))
                c.executemany(
                    "INSERT INTO chunks(path, start, end, heading, text, text_sha) VALUES (?,?,?,?,?,?)",
                    [(path, ch.start, ch.end, ch.heading, ch.text, hashlib.sha256(ch.text.encode()).hexdigest())
                     for ch in chunks],
                )
            c.commit()
            embedded = self._embed_pending(max_new_chunks)
            total = c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            pending = c.execute("SELECT COUNT(*) FROM chunks WHERE embedded=0").fetchone()[0]
            return SyncReport(len(files), total, embedded, pending, self.backend)

    def _drop_file(self, path: str) -> None:
        # Fixed SQL + parameters only: no SQL text is ever built from data.
        ids = [(r[0],) for r in self.conn.execute("SELECT id FROM chunks WHERE path=?", (path,))]
        if ids:
            self.conn.executemany("DELETE FROM vectors WHERE chunk_id=?", ids)
            if self.backend == "sqlite-vec":
                self.conn.executemany("DELETE FROM vec_chunks WHERE rowid=?", ids)
            self.conn.execute("DELETE FROM chunks WHERE path=?", (path,))
        self.conn.execute("DELETE FROM files WHERE path=?", (path,))

    def _embed_pending(self, budget: int) -> int:
        rows = self.conn.execute("SELECT id, text, text_sha FROM chunks WHERE embedded=0 LIMIT ?", (budget,)).fetchall()
        if not rows:
            return 0
        model = self.embedder.model
        keys = [hashlib.sha256(f"{model}\0{sha}".encode()).hexdigest() for _, _, sha in rows]
        cached: dict[str, bytes] = {}
        for key in keys:
            row = self.conn.execute("SELECT vec FROM emb_cache WHERE key=?", (key,)).fetchone()
            if row:
                cached[key] = row[0]
        todo = [(i, row) for i, row in enumerate(rows) if keys[i] not in cached]
        if todo:
            for start in range(0, len(todo), 32):  # batches keep each Ollama request small
                batch = todo[start : start + 32]
                vecs = self.embedder.embed_documents([row[1] for _, row in batch])
                for (i, _), v in zip(batch, vecs, strict=True):
                    if len(v) != self.embedder.dims:
                        raise ValueError(f"embedding has {len(v)} dims, expected {self.embedder.dims}")
                    blob = _pack(_normalise(v))
                    cached[keys[i]] = blob
                    self.conn.execute("INSERT OR REPLACE INTO emb_cache VALUES (?, ?)", (keys[i], blob))
        for i, (cid, _, _) in enumerate(rows):
            blob = cached[keys[i]]
            self.conn.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)", (cid, blob))
            if self.backend == "sqlite-vec":
                self.conn.execute("DELETE FROM vec_chunks WHERE rowid=?", (cid,))
                self.conn.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)", (cid, blob))
            self.conn.execute("UPDATE chunks SET embedded=1 WHERE id=?", (cid,))
        self.conn.commit()
        return len(rows)

    # --- search -------------------------------------------------------------

    def search(self, query: str, k: int = 20, path_prefix: str = "") -> list[VectorHit]:
        q = _normalise(self.embedder.embed_query(query))
        with self._lock:
            if self.backend == "sqlite-vec":
                # Over-fetch, then filter by folder (vec0 KNN can't take a WHERE on another table).
                rows = self.conn.execute(
                    "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                    (_pack(q), k * 5),
                ).fetchall()
                # Ties (equal distance) come back in no defined order; ranking must be deterministic.
                rows.sort(key=lambda r: (round(r[1], 5), r[0]))
            else:
                rows = []
                for cid, blob in self.conn.execute("SELECT chunk_id, vec FROM vectors"):
                    v = _unpack(blob)
                    rows.append((cid, 1.0 - sum(a * b for a, b in zip(q, v, strict=True))))
                rows.sort(key=lambda r: (round(r[1], 5), r[0]))  # same tie-break as sqlite-vec
                rows = rows[: k * 5]
            hits: list[VectorHit] = []
            for cid, dist in rows:
                r = self.conn.execute("SELECT path, start, end, heading, text FROM chunks WHERE id=?", (cid,)).fetchone()
                if r and r[0].startswith(path_prefix):
                    hits.append(VectorHit(Chunk(r[0], r[1], r[2], r[3], r[4]), round(float(dist), 4)))
                if len(hits) >= k:
                    break
            return hits
