"""Phase 5.5: semantic index (sqlite-vec / pure Python), hybrid search with rank fusion.

A fake embedder gives synonyms the same "concept" dimension, so tests can prove that
semantic search finds MEANING ("RAM" -> "memory") where BM25 only finds WORDS.
Live: FOREMAN_LIVE_TESTS=1 uses the real nomic-embed-text through Ollama.
"""

from __future__ import annotations

import hashlib
import math
import os

import pytest

from app.config import load_settings
from app.memory.vector_index import OllamaEmbedder, VectorIndex
from app.security.policy import DEFAULT_POLICY
from app.tools.base import ToolContext
from app.tools.runtime import ToolRuntime
from app.tools.search import DocsSearcher, make_search_docs, reciprocal_rank_fusion
from app.tools.workspace import Workspace

CONCEPTS = {  # word -> concept dimension; synonyms share one
    "ram": 0, "memory": 0, "swap": 0,
    "disk": 1, "storage": 1, "space": 1,
    "slow": 2, "latency": 2, "lag": 2, "laggy": 2, "sluggish": 2,
    "password": 3, "credential": 3, "secret": 3,
    "pasta": 4, "cooking": 4, "boil": 4,
}
DIMS = 16


class FakeEmbedder:
    model, dims = "fake-concepts", DIMS

    def __init__(self) -> None:
        self.calls = 0
        self.texts = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIMS
        for w in text.lower().replace(".", " ").replace(",", " ").split():
            w = w.removeprefix("search_document:").removeprefix("search_query:")
            if w in CONCEPTS:
                v[CONCEPTS[w]] += 1.0
            elif len(w) > 3:  # other words: weak hashed noise in the upper dims
                v[5 + int(hashlib.md5(w.encode(), usedforsecurity=False).hexdigest(), 16) % (DIMS - 5)] += 0.1
        return v if any(v) else [1e-6] * DIMS

    def embed_documents(self, texts):
        self.calls += 1
        self.texts += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class DownEmbedder(FakeEmbedder):
    def embed_documents(self, texts):
        raise ConnectionError("ollama not running")

    def embed_query(self, text):
        raise ConnectionError("ollama not running")


@pytest.fixture
def ws(tmp_path) -> Workspace:
    root = tmp_path / "workspace"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "perf.md").write_text("# Performance\n\nHigh memory consumption makes the laptop sluggish.\n")
    (root / "docs" / "disk.md").write_text("# Storage\n\nFree up disk space by clearing old Docker images.\n")
    (root / "docs" / "food.md").write_text("# Cooking\n\nBoil pasta for nine minutes.\n")
    (root / "notes").mkdir()
    (root / "notes" / "ram.md").write_text("# RAM upgrade\n\nThe RAM upgrade arrives Friday.\n")
    return Workspace(root)


def rt_for(ws: Workspace, tmp_path, embedder) -> tuple[ToolRuntime, VectorIndex]:
    vi = VectorIndex(tmp_path / "index.db", embedder)
    return ToolRuntime([make_search_docs(ws, vector_factory=lambda: vi)], policy=DEFAULT_POLICY), vi


CTX = ToolContext("research_agent")


def search(rt, **kw):
    r = rt.execute("search_docs", kw, CTX)
    assert r.ok, r.error
    return r.data


def test_semantic_finds_meaning_that_keywords_miss(ws, tmp_path) -> None:
    rt, _ = rt_for(ws, tmp_path, FakeEmbedder())
    kw = search(rt, query="why is RAM usage so laggy", mode="keyword")
    assert not any(h["citation"].startswith("docs/perf.md") for h in kw["hits"])  # no shared word
    sem = search(rt, query="why is RAM usage so laggy", mode="semantic")
    assert sem["hits"][0]["citation"].startswith("docs/perf.md")  # "memory ... sluggish"


def test_hybrid_fuses_both_and_labels_the_source(ws, tmp_path) -> None:
    rt, _ = rt_for(ws, tmp_path, FakeEmbedder())
    d = search(rt, query="RAM slow", mode="hybrid", top_k=5)
    assert d["mode_used"] == "keyword+semantic"
    by = {h["citation"].split(":")[0]: h["matched_by"] for h in d["hits"]}
    assert by["notes/ram.md"] == ["keyword", "semantic"]  # the word "RAM" AND the concept
    assert by["docs/perf.md"] == ["semantic"]  # meaning only
    assert "docs/food.md" not in by  # unrelated: beyond the distance cutoff, so not returned at all


def test_semantic_search_drops_unrelated_nearest_neighbours(ws, tmp_path) -> None:
    """Vector search always has SOME nearest chunk; without a cutoff, 'boil pasta' answers a RAM question."""
    rt, _ = rt_for(ws, tmp_path, FakeEmbedder())
    d = search(rt, query="RAM laggy", mode="semantic", top_k=10)
    files = [h["citation"].split(":")[0] for h in d["hits"]]
    assert "docs/food.md" not in files and "docs/perf.md" in files
    assert all(h["semantic_distance"] <= 0.6 for h in d["hits"])


def test_rrf_rewards_agreement() -> None:
    s = reciprocal_rank_fusion([("a", 1), ("b", 2)], [("b", 1), ("c", 2)])
    assert max(s, key=s.get) == "b"  # 2nd + 1st beats 1st in only one list
    assert math.isclose(s["b"], 1 / 62 + 1 / 61)


def test_index_is_incremental_and_cached(ws, tmp_path) -> None:
    emb = FakeEmbedder()
    vi = VectorIndex(tmp_path / "index.db", emb)
    searcher = DocsSearcher(ws)
    first = vi.sync(searcher.chunked(ws.root))
    assert first.chunks_embedded_now == first.chunks_total > 0 and first.pending == 0
    texts_after_first = emb.texts

    assert vi.sync(searcher.chunked(ws.root)).chunks_embedded_now == 0  # nothing changed
    (ws.root / "docs" / "perf.md").write_text("# Performance\n\nSwap usage is high.\n")
    assert vi.sync(searcher.chunked(ws.root)).chunks_embedded_now == 1  # only the changed file
    (ws.root / "notes" / "ram.md").rename(ws.root / "notes" / "moved.md")
    before = emb.texts
    vi.sync(searcher.chunked(ws.root))
    assert emb.texts == before  # same text under a new name: embedding came from the cache
    (ws.root / "docs" / "food.md").unlink()
    vi.sync(searcher.chunked(ws.root))
    assert not any(h.chunk.file == "docs/food.md" for h in vi.search("pasta cooking boil", 10))
    assert texts_after_first > 0


def test_embedding_budget_reports_pending(ws, tmp_path) -> None:
    vi = VectorIndex(tmp_path / "index.db", FakeEmbedder())
    rep = vi.sync(DocsSearcher(ws).chunked(ws.root), max_new_chunks=2)
    assert rep.chunks_embedded_now == 2 and rep.pending == rep.chunks_total - 2


def test_switching_model_rebuilds_instead_of_mixing_vectors(ws, tmp_path) -> None:
    db = tmp_path / "index.db"
    vi = VectorIndex(db, FakeEmbedder())
    vi.sync(DocsSearcher(ws).chunked(ws.root))
    vi.close()

    class Other(FakeEmbedder):
        model = "another-model"

    vi2 = VectorIndex(db, Other())
    assert vi2.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0  # old vectors discarded


def test_ollama_down_degrades_to_keywords(ws, tmp_path) -> None:
    rt, _ = rt_for(ws, tmp_path, DownEmbedder())
    d = search(rt, query="RAM upgrade", mode="hybrid")
    assert d["mode_used"] == "keyword" and "unavailable" in d["note"]
    assert d["hits"][0]["citation"].startswith("notes/ram.md")
    d2 = search(rt, query="RAM upgrade", mode="semantic")  # asked for meaning, still gets an answer
    assert d2["hits"] and "unavailable" in d2["note"]


def test_no_embedder_configured_is_explained(ws) -> None:
    rt = ToolRuntime([make_search_docs(ws)], policy=DEFAULT_POLICY)
    d = search(rt, query="memory")
    assert d["mode_used"] == "keyword" and "not configured" in d["note"]


def test_folder_filter_applies_to_semantic_hits(ws, tmp_path) -> None:
    rt, _ = rt_for(ws, tmp_path, FakeEmbedder())
    d = search(rt, query="memory ram", path="notes", mode="semantic")
    assert d["hits"] and all(h["citation"].startswith("notes/") for h in d["hits"])


def test_pure_python_backend_gives_same_ranking(ws, tmp_path) -> None:
    a = VectorIndex(tmp_path / "a.db", FakeEmbedder())
    b = VectorIndex(tmp_path / "b.db", FakeEmbedder())
    b.backend = "python"  # simulate a Python build without SQLite extension loading
    chunks = DocsSearcher(ws).chunked(ws.root)
    a.sync(chunks)
    b.sync(chunks)
    for q in ("disk storage space", "memory", "pasta"):  # includes ties (equally unrelated chunks)
        ra, rb = a.search(q, 4), b.search(q, 4)
        assert [h.chunk.file for h in ra] == [h.chunk.file for h in rb], q
        assert [h.distance for h in ra] == pytest.approx([h.distance for h in rb], abs=1e-4)


def test_tests_never_touch_real_data_dir() -> None:
    s = load_settings()
    assert "foreman-data" in str(s.data_dir) and s.embed_model == ""  # tests/conftest.py isolation


@pytest.mark.skipif(os.getenv("FOREMAN_LIVE_TESTS") != "1", reason="set FOREMAN_LIVE_TESTS=1 to run")
def test_live_nomic_embeddings_find_synonyms(ws, tmp_path) -> None:
    emb = OllamaEmbedder("nomic-embed-text", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    try:
        emb.embed_query("ping")
    except Exception as exc:
        pytest.skip(f"Ollama / nomic-embed-text not available: {exc}")
    rt, _ = rt_for(ws, tmp_path, emb)
    d = search(rt, query="my computer feels laggy because RAM is full", mode="semantic", top_k=2)
    assert any(h["citation"].startswith("docs/perf.md") for h in d["hits"]), d


def test_search_output_stays_small(ws, tmp_path) -> None:
    """Live run: top_k=20 x 700-char snippets = 12.5K chars in one result; every later step hit the TPM limit."""
    rt, _ = rt_for(ws, tmp_path, FakeEmbedder())
    assert rt.execute("search_docs", {"query": "ram", "top_k": 20}, CTX).status.value == "invalid_input"
    (ws.root / "docs" / "long.md").write_text("# Long\n\n" + "memory " * 2000)
    d = search(rt, query="memory", top_k=10)
    assert all(len(h["snippet"]) <= 460 for h in d["hits"])
