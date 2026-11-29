"""Review long-term memory (data/memory.db). Agents can save and search facts; only humans delete them.

    python scripts/memory.py list                 # every fact with its source
    python scripts/memory.py search "jinja2"
    python scripts/memory.py delete <key>
    python scripts/memory.py clear                # delete all facts for this user (asks first)
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.memory.longterm import namespace, open_store  # noqa: E402
from app.tools.search import Bm25Index, Chunk  # noqa: E402


def show(items) -> None:
    if not items:
        print("No facts.")
        return
    for it in items:
        v = it.value
        print(f"\n[{it.key}] {v['fact']}")
        print(f"   evidence: {textwrap.shorten(v['evidence'], 160)}")
        ref = f" ({v['source_ref']})" if v.get("source_ref") else ""
        print(f"   source:   {v['source_tool']}{ref} in thread {v.get('thread_id')} by {v.get('role')} at {v.get('saved_at')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list", "search", "delete", "clear"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--user", default="local")
    args = ap.parse_args()
    s = load_settings()
    db = s.data_dir / "memory.db"
    if not db.exists():
        print(f"No long-term memory yet ({db}).")
        return 0
    ns = namespace(args.user)
    with open_store(db) as store:
        items = store.search(ns, limit=10_000)
        if args.command == "list":
            show(sorted(items, key=lambda it: it.value.get("saved_at", "")))
            print(f"\n{len(items)} fact(s) for user {args.user!r}.")
        elif args.command == "search":
            if not args.arg:
                ap.error("search needs a query")
            idx = Bm25Index([Chunk(it.key, 0, 0, None, f"{it.value['fact']} {it.value['evidence']}") for it in items])
            keys = [c.file for _, c in idx.search(args.arg, 10)]
            show([it for k in keys for it in items if it.key == k])
        elif args.command == "delete":
            if not args.arg or store.get(ns, args.arg) is None:
                ap.error("delete needs an existing key (see: list)")
            store.delete(ns, args.arg)
            print("Deleted.")
        elif args.command == "clear" and input(f"Delete all {len(items)} facts for {args.user!r}? [y/N] ").strip().lower() == "y":
            for it in items:
                store.delete(ns, it.key)
            print("Cleared.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
