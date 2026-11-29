"""Build the semantic index for the workspace, and compare search modes side by side.

    ollama pull nomic-embed-text                       # once
    python scripts/index_docs.py                       # embed everything (incremental on re-runs)
    python scripts/index_docs.py --compare "laptop feels slow when RAM is full"
    python scripts/index_docs.py --calibrate          # where does unrelated text land? suggests a cutoff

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
    table: list[list[str]] = []
    for i in range(5):
        row = []
        for mode in ("keyword", "semantic", "hybrid"):
            hits = cols[mode]["hits"]
            cell = "-"
            if i < len(hits):
                cell = hits[i]["citation"]
                if mode == "semantic" and hits[i].get("semantic_distance") is not None:
                    cell += f" d={hits[i]['semantic_distance']:.2f}"
                if mode == "hybrid":
                    cell += " [" + "+".join(h[0] for h in hits[i]["matched_by"]) + "]"
            row.append(cell)
        table.append(row)
    heads = ["KEYWORD (BM25)", "SEMANTIC (embeddings)", "HYBRID (RRF) [matched by]"]
    widths = [max(len(heads[c]), *(len(r[c]) for r in table)) + 2 for c in range(3)]
    print("#  " + "".join(h.ljust(w) for h, w in zip(heads, widths, strict=True)))
    for i, row in enumerate(table, 1):
        print(f"{i:<3}" + "".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)))
    print("\n[k] = keyword, [s] = semantic, [k+s] = found by both (ranked highest by RRF)")
    print(f"d = cosine distance; semantic hits with d > {max_distance} are dropped (FOREMAN_SEMANTIC_MAX_DISTANCE)")


UNRELATED_PROBES = (
    "recipe for a chocolate birthday cake",
    "who won the football world cup final",
    "how to grow tomatoes in a small garden",
    "history of the roman empire",
    "best beaches to visit in the summer",
)


def calibrate(vi, current: float) -> None:
    """Where does NOISE land? Probe with queries unrelated to the workspace.

    The nearest chunk to an unrelated query shows how close 'nothing relevant' looks with
    this model on these documents. The cutoff should sit below that, and above the
    distances of real matches (see --compare).
    """
    print("\nnearest chunk for queries that should match NOTHING in the workspace:")
    nearest = []
    for q in UNRELATED_PROBES:
        hits = vi.search(q, 1)
        if hits:
            nearest.append(hits[0].distance)
            print(f"  d={hits[0].distance:.3f}  {q!r} -> {hits[0].chunk.file}:{hits[0].chunk.start}")
    if not nearest:
        print("  index is empty")
        return
    floor = min(nearest)
    suggestion = round(floor - 0.03, 2)
    print(f"\nclosest noise: d={floor:.3f}.  current cutoff: {current}.")
    if current >= floor:
        print(f"  The cutoff lets noise through. Suggested: FOREMAN_SEMANTIC_MAX_DISTANCE={suggestion}")
    else:
        print(f"  The cutoff is below the noise (good). Margin: {floor - current:.2f}.")
    print("  Check with --compare that your real matches still fall under the cutoff.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", metavar="QUERY", help="show keyword vs semantic vs hybrid results")
    ap.add_argument("--calibrate", action="store_true", help="measure how close unrelated queries get")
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
        if args.calibrate:
            calibrate(vi, s.semantic_max_distance)
    except Exception as exc:
        print(f"\nFailed: {type(exc).__name__}: {exc}\nIs Ollama running, and is the model pulled?  "
              f"ollama pull {s.embed_model}")
        return 1
    finally:
        vi.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
