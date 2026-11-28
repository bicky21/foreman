"""Append-only audit trail for tool calls (JSON Lines).

One line per event, already redacted, so the file can be shipped to a log
pipeline (Loki, ELK, Datadog) without leaking secrets. Writes are guarded by
a lock so parallel tool calls never interleave half-lines.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from app.security.redaction import redact_obj


class AuditSink(Protocol):
    def write(self, event: dict[str, Any]) -> None: ...


class JsonlAuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def write(self, event: dict[str, Any]) -> None:
        record = {"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), **redact_obj(event)}
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


class MemoryAuditLog:
    """In-memory sink for tests."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def write(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(redact_obj(event))
