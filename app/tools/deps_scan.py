"""scan_dependencies: check Python dependencies against OSV.dev (the database behind pip-audit).

OSV (osv.dev, run by Google, free, no key) aggregates GitHub Security
Advisories, PyPA advisories and CVEs. Flow:

    requirements.txt -> parse pins -> POST /v1/querybatch (one request for all)
        -> vuln ids -> GET /v1/vulns/{id} (cached on disk 24h) -> report with fix versions

Production details: one batched request instead of N, retries with backoff
on 429/5xx, an on-disk cache so repeat scans are instant and work through
short outages, and a hard cap on how many advisories we fetch.
Only package NAMES and VERSIONS leave the machine, never your code.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import Field, model_validator

from app.tools.base import Risk, ToolFailure, ToolInput, ToolOutput, ToolSpec
from app.tools.workspace import Workspace

OSV_URL = "https://api.osv.dev"
CACHE_TTL_S = 24 * 3600
MAX_VULN_DETAILS = 200
_REQ_LINE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._\-]*)\s*(?:\[[^\]]*\])?\s*(==|===|>=|<=|~=|!=|>|<)?\s*([^\s;,#]*)")
_SEVERITY = {"critical": "critical", "high": "high", "moderate": "medium", "medium": "medium", "low": "low"}


def normalize(name: str) -> str:
    """PEP 503 name normalisation: Django, django, DJANGO_ -> django."""
    return re.sub(r"[-_.]+", "-", name).lower()


class Package(ToolInput):
    name: str
    version: str


class ScanDepsInput(ToolInput):
    path: str | None = Field(None, description="requirements*.txt file in the workspace.")
    packages: list[Package] | None = Field(None, description="Or an explicit list of {name, version}.")

    @model_validator(mode="after")
    def one_source(self) -> ScanDepsInput:
        if (self.path is None) == (self.packages is None):
            raise ValueError("give exactly one of 'path' or 'packages'")
        if self.packages is not None and not 1 <= len(self.packages) <= 1000:
            raise ValueError("packages must contain 1-1000 items")
        return self


class Advisory(ToolOutput):
    id: str
    aliases: list[str]
    summary: str
    severity: str  # critical | high | medium | low | unknown
    fixed_in: list[str]
    url: str


class VulnerablePackage(ToolOutput):
    name: str
    version: str
    advisories: list[Advisory]


class ScanDepsOutput(ToolOutput):
    source: str
    packages_checked: int
    unpinned: list[str]  # can't be checked exactly: pin with == or use a lock file
    vulnerable: list[VulnerablePackage]
    counts_by_severity: dict[str, int]


def parse_requirements(text: str) -> tuple[list[Package], list[str]]:
    pinned: list[Package] = []
    unpinned: list[str] = []
    for raw in text.splitlines():
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith(("#", "-", "git+", "http:", "https:", "file:")):
            continue  # options (-r, -e, --hash...) and URL installs are out of scope
        m = _REQ_LINE.match(line)
        if not m:
            continue
        name, op, version = m.group(1), m.group(2), m.group(3)
        if op in ("==", "===") and version and "*" not in version:
            pinned.append(Package(name=name, version=version))
        else:
            unpinned.append(name)
    return pinned, unpinned


ClientFactory = Callable[[], httpx.Client]


def default_client() -> httpx.Client:
    return httpx.Client(base_url=OSV_URL, timeout=httpx.Timeout(15.0, connect=5.0),
                        headers={"User-Agent": "foreman-security-agent/0.4"})


class OsvClient:
    def __init__(self, client: httpx.Client, cache_dir: Path | None, sleep: Callable[[float], None] = time.sleep) -> None:
        self.http = client
        self.cache_dir = cache_dir
        self.sleep = sleep

    def _request(self, method: str, url: str, **kw) -> dict:
        delay = 1.0
        for attempt in range(4):
            try:
                r = self.http.request(method, url, **kw)
            except httpx.TransportError as exc:
                if attempt == 3:
                    raise ToolFailure("osv_unreachable", f"Could not reach OSV.dev: {type(exc).__name__}") from exc
            else:
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 404:
                    return {}
                if r.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise ToolFailure("osv_error", f"OSV.dev returned HTTP {r.status_code}")
                retry_after = r.headers.get("retry-after", "")
                delay = float(retry_after) if retry_after.isdigit() else delay
            self.sleep(min(delay, 10.0))
            delay *= 2
        raise ToolFailure("osv_error", "OSV.dev request failed")  # pragma: no cover

    def query_batch(self, packages: list[Package]) -> list[list[str]]:
        ids: list[list[str]] = []
        for i in range(0, len(packages), 1000):  # OSV batch limit
            chunk = packages[i : i + 1000]
            body = {"queries": [{"package": {"name": p.name, "ecosystem": "PyPI"}, "version": p.version} for p in chunk]}
            data = self._request("POST", "/v1/querybatch", json=body)
            results = data.get("results", [])
            if len(results) != len(chunk):
                raise ToolFailure("osv_error", "OSV.dev returned a malformed batch response")
            ids += [[v["id"] for v in r.get("vulns", [])] for r in results]
        return ids

    def vuln(self, vuln_id: str) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9.\-:_]+", vuln_id):
            raise ToolFailure("osv_error", "Unexpected advisory id format")
        cached = self.cache_dir / f"{vuln_id}.json" if self.cache_dir else None
        if cached and cached.exists() and time.time() - cached.stat().st_mtime < CACHE_TTL_S:
            return json.loads(cached.read_text(encoding="utf-8"))
        data = self._request("GET", f"/v1/vulns/{vuln_id}")
        if cached and data:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(data), encoding="utf-8")
        return data


def to_advisory(v: dict, package: str) -> Advisory:
    sev = str((v.get("database_specific") or {}).get("severity", "")).lower()
    fixed: list[str] = []
    for aff in v.get("affected", []):
        pkg = aff.get("package", {})
        if pkg.get("ecosystem") != "PyPI" or normalize(pkg.get("name", "")) != normalize(package):
            continue
        for rng in aff.get("ranges", []):
            fixed += [e["fixed"] for e in rng.get("events", []) if "fixed" in e]
    summary = v.get("summary") or (v.get("details") or "").strip().split("\n", 1)[0]
    return Advisory(
        id=v.get("id", "?"),
        aliases=sorted(a for a in v.get("aliases", []) if a.startswith(("CVE-", "GHSA-", "PYSEC-")))[:5],
        summary=summary[:300],
        severity=_SEVERITY.get(sev, "unknown"),
        fixed_in=sorted(set(fixed))[:5],
        url=f"https://osv.dev/vulnerability/{v.get('id', '')}",
    )


def make_scan_dependencies(
    ws: Workspace, cache_dir: Path | None = None, client_factory: ClientFactory = default_client,
    sleep: Callable[[float], None] = time.sleep,
) -> ToolSpec[ScanDepsInput, ScanDepsOutput]:
    def scan_dependencies(inp: ScanDepsInput) -> ScanDepsOutput:
        if inp.path is not None:
            f = ws.resolve(inp.path)
            if not f.is_file() or f.stat().st_size > 1_000_000:
                raise ToolFailure("bad_requirements_file", f"{inp.path!r} is not a readable requirements file.")
            packages, unpinned = parse_requirements(f.read_text(encoding="utf-8", errors="replace"))
            source = ws.rel(f)
        else:
            packages, unpinned, source = list(inp.packages or []), [], "inline"

        seen: dict[str, Package] = {}
        for p in packages:  # de-duplicate by normalised name, last pin wins
            seen[normalize(p.name)] = p
        packages = list(seen.values())

        vulnerable: list[VulnerablePackage] = []
        counts: dict[str, int] = {}
        if packages:
            with client_factory() as http:
                osv = OsvClient(http, cache_dir, sleep)
                fetched = 0
                for pkg, ids in zip(packages, osv.query_batch(packages), strict=True):
                    advisories: list[Advisory] = []
                    known: set[str] = set()  # ids + aliases already reported for this package
                    # GHSA first: it usually carries a severity; PYSEC/CVE duplicates are then skipped.
                    for vid in sorted(ids, key=lambda i: (not i.startswith("GHSA-"), i)):
                        if vid in known:
                            continue
                        if fetched >= MAX_VULN_DETAILS:
                            break
                        fetched += 1
                        adv = to_advisory(osv.vuln(vid) or {"id": vid}, pkg.name)
                        if adv.id in known or known & set(adv.aliases):
                            continue  # same vulnerability under another database's name
                        known |= {adv.id, *adv.aliases}
                        advisories.append(adv)
                    if advisories:
                        vulnerable.append(VulnerablePackage(name=pkg.name, version=pkg.version, advisories=advisories))
                        for a in advisories:
                            counts[a.severity] = counts.get(a.severity, 0) + 1
        return ScanDepsOutput(
            source=source, packages_checked=len(packages), unpinned=sorted(set(unpinned)),
            vulnerable=vulnerable, counts_by_severity=counts,
        )

    return ToolSpec(
        name="scan_dependencies",
        description="Check pinned Python dependencies (a requirements*.txt in the workspace, or a list of "
        "{name, version}) for known vulnerabilities using the OSV.dev database. Returns advisories with "
        "CVE/GHSA ids, severity and the versions that fix them. Sends only package names and versions.",
        input_model=ScanDepsInput,
        output_model=ScanDepsOutput,
        func=scan_dependencies,
        risk=Risk.READ_ONLY,
        timeout_s=60,
        max_output_chars=40_000,
        tags=frozenset({"network"}),
    )
