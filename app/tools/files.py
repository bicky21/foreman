"""Read-only file tools, locked to the workspace.

Outputs are bounded (bytes, lines, entries) so a 2 GB log or a 100k-file
folder can't blow the model's context window or the process memory.
"""

from __future__ import annotations

import fnmatch
import mimetypes
import os
from pathlib import Path
from typing import Literal

from pydantic import Field

from app.tools.base import Risk, ToolFailure, ToolInput, ToolOutput, ToolSpec
from app.tools.workspace import SKIP_DIRS, Workspace, is_denied_name

MAX_READ_BYTES = 2 * 1024 * 1024  # refuse files larger than this outright
SNIFF_BYTES = 8192


def looks_binary(path: Path) -> bool:
    with path.open("rb") as fh:
        chunk = fh.read(SNIFF_BYTES)
    if b"\x00" in chunk:
        return True
    try:
        chunk.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A multi-byte char cut at the chunk edge is fine; real binary fails earlier.
        return exc.start < len(chunk) - 4
    return False


# --- list_files -------------------------------------------------------------


class ListFilesInput(ToolInput):
    path: str = Field(".", description="Folder relative to the workspace root.")
    pattern: str = Field("*", description="Glob on the file name, e.g. '*.py' or '*.log'.")
    recursive: bool = Field(True, description="Include sub-folders.")
    max_entries: int = Field(200, ge=1, le=1000)


class FileEntry(ToolOutput):
    path: str
    type: Literal["file", "dir"]
    size_bytes: int


class ListFilesOutput(ToolOutput):
    root: str
    entries: list[FileEntry]
    total_seen: int
    limited: bool


def make_list_files(ws: Workspace) -> ToolSpec[ListFilesInput, ListFilesOutput]:
    def list_files(inp: ListFilesInput) -> ListFilesOutput:
        base = ws.resolve(inp.path)
        if not base.is_dir():
            raise ToolFailure("not_a_directory", f"{inp.path!r} is a file. Use read_file.")
        entries: list[FileEntry] = []
        seen = 0
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not is_denied_name(d))
            current = Path(dirpath)
            for name in sorted(filenames):
                if is_denied_name(name) or not fnmatch.fnmatch(name, inp.pattern):
                    continue
                p = current / name
                if p.is_symlink() and not p.resolve().is_relative_to(ws.root):
                    continue  # never list escape hatches
                seen += 1
                if len(entries) < inp.max_entries:
                    entries.append(FileEntry(path=ws.rel(p), type="file", size_bytes=p.stat().st_size))
            if not inp.recursive:
                for d in dirnames:
                    seen += 1
                    if len(entries) < inp.max_entries:
                        entries.append(FileEntry(path=ws.rel(current / d), type="dir", size_bytes=0))
                break
        return ListFilesOutput(root=ws.rel(base), entries=entries, total_seen=seen, limited=seen > len(entries))

    return ToolSpec(
        name="list_files",
        description="List files in the workspace (read-only). Use before read_file to find paths. "
        "Secrets files (.env, keys) are never listed.",
        input_model=ListFilesInput,
        output_model=ListFilesOutput,
        func=list_files,
        risk=Risk.READ_ONLY,
        timeout_s=10,
    )


# --- read_file --------------------------------------------------------------


class ReadFileInput(ToolInput):
    path: str = Field(description="File path relative to the workspace root.")
    start_line: int = Field(1, ge=1, description="First line to return (1-based).")
    max_lines: int = Field(200, ge=1, le=2000, description="How many lines to return.")


class ReadFileOutput(ToolOutput):
    path: str
    mime_type: str
    size_bytes: int
    total_lines: int
    start_line: int
    end_line: int
    content: str  # each line prefixed with its number, e.g. "  12| text"
    has_more: bool


def make_read_file(ws: Workspace) -> ToolSpec[ReadFileInput, ReadFileOutput]:
    def read_file(inp: ReadFileInput) -> ReadFileOutput:
        path = ws.resolve(inp.path)
        if path.is_dir():
            raise ToolFailure("is_a_directory", f"{inp.path!r} is a folder. Use list_files.")
        size = path.stat().st_size
        if size > MAX_READ_BYTES:
            raise ToolFailure("file_too_large", f"{size} bytes exceeds the {MAX_READ_BYTES} byte limit.")
        if looks_binary(path):
            raise ToolFailure("binary_file", f"{inp.path!r} is binary; only text files can be read.")

        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total and inp.start_line > total:
            raise ToolFailure("line_out_of_range", f"File has {total} lines; start_line={inp.start_line}.")
        start = inp.start_line - 1
        chunk = lines[start : start + inp.max_lines]
        width = len(str(start + len(chunk)))
        content = "\n".join(f"{i:>{width}}| {line[:2000]}" for i, line in enumerate(chunk, start=inp.start_line))
        mime = mimetypes.guess_type(path.name)[0] or "text/plain"
        return ReadFileOutput(
            path=ws.rel(path),
            mime_type=mime,
            size_bytes=size,
            total_lines=total,
            start_line=inp.start_line,
            end_line=inp.start_line + len(chunk) - 1 if chunk else inp.start_line - 1,
            content=content,
            has_more=start + len(chunk) < total,
        )

    return ToolSpec(
        name="read_file",
        description="Read a text file from the workspace with line numbers (read-only). "
        "For long files, page with start_line/max_lines. Secret values in the output are redacted.",
        input_model=ReadFileInput,
        output_model=ReadFileOutput,
        func=read_file,
        risk=Risk.READ_ONLY,
        timeout_s=10,
        max_output_chars=60_000,
    )
