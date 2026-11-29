"""Shared test setup: every test is hermetic.

Tests must never read or write your real data/ folder (threads, audit log, semantic
index) or call a real embedding model by accident. Settings come from the environment
before .env (load_dotenv(override=False)), so setting variables here wins.
Live tests that need real services opt in explicitly.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_data(tmp_path, monkeypatch):
    monkeypatch.setenv("FOREMAN_DATA_DIR", str(tmp_path / "foreman-data"))
    monkeypatch.setenv("FOREMAN_EMBED_MODEL", "")  # semantic search tests use a fake embedder
