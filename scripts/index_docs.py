"""Build the semantic index for the workspace, and compare search modes side by side.

    ollama pull nomic-embed-text                       # once
    python scripts/index_docs.py                       # embed everything (incremental on re-runs)
    python scripts/index_docs.py --compare "laptop feels slow when RAM is full"

The agent's search_docs tool also indexes incrementally, but only up to 256 chunks per
call; building here first means the first agent search is fast and complete.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.tools.base import ToolContext  # noqa: E402
from app.tools.factory import default_vector_index  # noqa: E402
from app.tools.runtime import ToolRuntime  # noqa: E402
from app.tools.search import DocsSearcher, make_search_docs  # noqa: E402
from app.tools.workspace import Workspace  # noqa: E402


def build(ws: Workspace, vi) -> None:
    searcher = DocsSearcher(ws)
    files = searcher.chunked(ws.root)
    t0 = time.perf_counter()
    while True:
        rep = vi.sync(files, max_new_chunks=128)
        done = rep.chunks_total - rep.pending
        print(f"  embedded {done}/{rep.chunks_total} chunks from {rep.files_indexed} files "
              f"({rep.chunks_embedded_now} this batch, backend={rep.backend})", flush=True)
        if rep.pending == 0:
            break
    print(f"index ready in {time.perf_counter() - t0:.1f}s")


def compare(ws: Workspace, vi, query: str, max_distance: float) -> None:
    rt = ToolRuntime([make_search_docs(ws, vector_factory=lambda: vi, max_distance=max_distance)])
    ctx = ToolContext("research_agent")
    cols = {}
    for mode in ("keyword", "semantic", "hybrid"):
        r = rt.execute("search_docs", {"query": query, "mode": mode, "top_k": 5}, ctx)
        if not r.ok:
            print(f"{mode}: {r.error}")
            return
        cols[mode] = r.data
        if r.data.get("note"):
            print(f"note ({mode}): {r.data['note']}")
    print(f"\nquery: {query!r}\n")
    print(f"{'#':<3}{'KEYWORD (BM25)':<38}{'SEMANTIC (embeddings)':<38}HYBRID (RRF) [matched by]")
    for i in range(5):
        row = []
        for mode in ("keyword", "semantic", "hybrid"):
            hits = cols[mode]["hits"]
            if i < len(hits):
                cell = hits[i]["citation"]
                if mode == "semantic" and hits[i].get("semantic_distance") is not None:
                    cell += f" d={hits[i]['semantic_distance']:.2f}"
                if mode == "hybrid":
                    cell += " [" + "+".join(h[0] for h in hits[i]["matched_by"]) + "]"
            else:
                cell = "-"
            row.append(cell)
        print(f"{i + 1:<3}{row[0]:<38}{row[1]:<38}{row[2]}")
    print("\n[k] = keyword, [s] = semantic, [k+s] = found by both (ranked highest by RRF)")
    print(f"d = cosine distance; semantic hits with d > {max_distance} are dropped (FOREMAN_SEMANTIC_MAX_DISTANCE)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", metavar="QUERY", help="show keyword vs semantic vs hybrid results")
    args = ap.parse_args()
    s = load_settings()
    vi = default_vector_index(s)
    if vi is None:
        print("FOREMAN_EMBED_MODEL is empty: semantic search is off.")
        return 1
    ws = Workspace(s.workspace_dir).ensure()
    print(f"workspace={ws.root}  model={s.embed_model}  index={s.data_dir / 'index.db'}")
    try:
        build(ws, vi)
        if args.compare:
            compare(ws, vi, args.compare, s.semantic_max_distance)
    except Exception as exc:
        print(f"\nFailed: {type(exc).__name__}: {exc}\nIs Ollama running, and is the model pulled?  "
              f"ollama pull {s.embed_model}")
        return 1
    finally:
        vi.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
