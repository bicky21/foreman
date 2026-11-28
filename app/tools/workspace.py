"""Workspace jail: every file a tool touches must resolve inside one root folder.

Attacks this blocks (all seen in real agent incidents):
  * traversal        ../../etc/passwd
  * absolute paths   /home/bicky/.ssh/id_rsa
  * symlink escape   workspace/link -> /etc   (resolve() follows links first)
  * secret files     .env, id_rsa, *.pem inside the workspace itself
"""

from __future__ import annotations

import fnmatch
from pathlib import Path, PurePosixPath

from app.tools.base import ToolFailure

# Never readable by tools, even inside the workspace. Use scan_secrets to audit them.
DENIED_NAMES = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "id_ecdsa*",
    ".netrc", ".pgpass", "credentials", "credentials.json", "*.kdbx", ".git-credentials",
)
# Skipped when walking directories: noise, not user content.
SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build"})


def is_denied_name(name: str) -> bool:
    return any(fnmatch.fnmatch(name.lower(), pat) for pat in DENIED_NAMES) and name != ".env.example"


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def ensure(self) -> Workspace:
        self.root.mkdir(parents=True, exist_ok=True)
        return self

    def resolve(self, user_path: str, *, must_exist: bool = True) -> Path:
        """Map a model-supplied relative path to a real path inside the root, or fail."""
        raw = (user_path or ".").strip().replace("\\", "/")
        if "\x00" in raw:
            raise ToolFailure("invalid_path", "Path contains a NUL byte.")
        if PurePosixPath(raw).is_absolute() or (len(raw) > 1 and raw[1] == ":"):
            raise ToolFailure("path_outside_workspace", "Use a path relative to the workspace, not an absolute path.")

        candidate = (self.root / raw).resolve()  # follows symlinks, collapses ..
        if candidate != self.root and not candidate.is_relative_to(self.root):
            raise ToolFailure("path_outside_workspace", f"{user_path!r} resolves outside the workspace.")
        if must_exist and not candidate.exists():
            raise ToolFailure("not_found", f"{user_path!r} does not exist in the workspace.")
        if any(is_denied_name(part) for part in candidate.relative_to(self.root).parts):
            raise ToolFailure("sensitive_file", f"{user_path!r} is a protected secrets file and can't be read.")
        return candidate

    def rel(self, path: Path) -> str:
        r = path.resolve().relative_to(self.root).as_posix()
        return r or "."
