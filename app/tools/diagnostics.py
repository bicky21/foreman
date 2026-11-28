"""System diagnostics for the support agent. Never a shell.

Two tools, split by risk:
  system_diagnostics  READ_ONLY   metrics via psutil: CPU, memory, disks, network, top processes
  system_logs         SENSITIVE   failed systemd units + recent journal errors (logs can hold private data)

Every external command is a FIXED argv from an allowlist below. The model
chooses WHICH check to run from an enum, never the command text. That is the
difference between "controlled diagnostics" and "arbitrary shell".
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import time
from collections.abc import Sequence
from typing import Literal

import psutil
from pydantic import Field

from app.tools.base import Risk, ToolInput, ToolOutput, ToolSpec
from app.tools.sandbox import CommandRunner, subprocess_runner

Check = Literal["cpu", "memory", "disk", "network", "processes", "system"]
GiB = 1024**3


class DiagnosticsInput(ToolInput):
    checks: list[Check] = Field(
        default_factory=lambda: ["system", "cpu", "memory", "disk", "network"],
        description="Which checks to run. 'processes' lists the top 10 by memory and CPU.",
    )


class DiagnosticsOutput(ToolOutput):
    results: dict[str, dict]
    warnings: list[str]  # plain-language problems found, e.g. "Disk / is 93% full"


def _system() -> dict:
    return {
        "os": f"{platform.system()} {platform.release()}",
        "distro": _os_release(),
        "hostname_set": bool(platform.node()),  # don't leak the name itself
        "python": platform.python_version(),
        "uptime_hours": round((time.time() - psutil.boot_time()) / 3600, 1),
        "cpu_count": psutil.cpu_count(logical=True),
    }


def _os_release() -> str:
    try:
        with open("/etc/os-release", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.platform()


def _cpu(warn: list[str]) -> dict:
    pct = psutil.cpu_percent(interval=0.5)
    load = [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None
    out: dict = {"percent": pct, "load_avg_1_5_15": load}
    temps = getattr(psutil, "sensors_temperatures", lambda: {})() or {}
    hottest = max((t.current for ts in temps.values() for t in ts if t.current), default=None)
    if hottest is not None:
        out["max_temp_c"] = round(hottest, 1)
        if hottest >= 90:
            warn.append(f"CPU/GPU sensor at {hottest:.0f}°C (thermal throttling likely)")
    n = psutil.cpu_count() or 1
    if load and load[0] > n * 1.5:
        warn.append(f"Load average {load[0]} is high for {n} CPUs")
    return out


def _memory(warn: list[str]) -> dict:
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    if vm.percent >= 90:
        warn.append(f"RAM {vm.percent:.0f}% used ({vm.available / GiB:.1f} GiB free)")
    if sw.total and sw.percent >= 50:
        warn.append(f"Swap {sw.percent:.0f}% used: the system is short on RAM")
    return {
        "total_gib": round(vm.total / GiB, 1), "available_gib": round(vm.available / GiB, 1),
        "percent": vm.percent, "swap_total_gib": round(sw.total / GiB, 1), "swap_percent": sw.percent,
    }


_SKIP_FS = {"squashfs", "tmpfs", "devtmpfs", "overlay", "proc", "sysfs", "cgroup2", "efivarfs", "fuse.portal"}


def _disk(warn: list[str]) -> dict:
    disks = []
    for part in psutil.disk_partitions(all=False):
        if part.fstype in _SKIP_FS or part.mountpoint.startswith(("/snap", "/var/lib/docker", "/boot/efi")):
            continue
        try:
            u = psutil.disk_usage(part.mountpoint)
        except OSError:
            continue
        disks.append({"mount": part.mountpoint, "fs": part.fstype, "total_gib": round(u.total / GiB, 1),
                      "free_gib": round(u.free / GiB, 1), "percent": u.percent})
        if u.percent >= 90:
            warn.append(f"Disk {part.mountpoint} is {u.percent:.0f}% full ({u.free / GiB:.1f} GiB free)")
    return {"disks": disks[:20]}


def _network(warn: list[str]) -> dict:
    stats = psutil.net_if_stats()
    io = psutil.net_io_counters(pernic=True)
    ifaces = []
    for name, st in sorted(stats.items()):
        if name == "lo" or name.startswith(("veth", "br-", "docker")):
            continue
        c = io.get(name)
        ifaces.append({
            "name": name, "up": st.isup, "speed_mbps": st.speed,
            "errors_in": c.errin if c else 0, "errors_out": c.errout if c else 0,
            "drops_in": c.dropin if c else 0,
        })
        if c and (c.errin + c.errout) > 1000:
            warn.append(f"Interface {name} has {c.errin + c.errout} packet errors")
    if ifaces and not any(i["up"] for i in ifaces):
        warn.append("No network interface is up")
    return {"interfaces": ifaces[:15]}


def _processes() -> dict:
    procs = []
    for p in psutil.process_iter(["pid", "name", "memory_percent", "cpu_percent", "username"]):
        info = p.info
        procs.append({"pid": info["pid"], "name": info["name"], "mem_percent": round(info["memory_percent"] or 0, 1),
                      "cpu_percent": info["cpu_percent"] or 0.0, "is_root": info["username"] == "root"})
    # Command lines are deliberately NOT collected: they often contain tokens and passwords.
    return {
        "top_by_memory": sorted(procs, key=lambda x: -x["mem_percent"])[:10],
        "process_count": len(procs),
    }


def make_system_diagnostics() -> ToolSpec[DiagnosticsInput, DiagnosticsOutput]:
    def system_diagnostics(inp: DiagnosticsInput) -> DiagnosticsOutput:
        warn: list[str] = []
        run = {
            "system": _system, "cpu": lambda: _cpu(warn), "memory": lambda: _memory(warn),
            "disk": lambda: _disk(warn), "network": lambda: _network(warn), "processes": _processes,
        }
        results: dict[str, dict] = {}
        for check in dict.fromkeys(inp.checks):  # de-duplicate, keep order
            try:
                results[check] = run[check]()
            except Exception as exc:  # one failing probe must not hide the others
                results[check] = {"error": f"{type(exc).__name__}: {exc}"}
        return DiagnosticsOutput(results=results, warnings=warn)

    return ToolSpec(
        name="system_diagnostics",
        description="Read-only health check of THIS machine: OS, CPU load and temperature, RAM and swap, "
        "disk space per mount, network interfaces and errors, top processes by memory. "
        "Returns metrics plus plain-language warnings. Runs no commands.",
        input_model=DiagnosticsInput,
        output_model=DiagnosticsOutput,
        func=system_diagnostics,
        risk=Risk.READ_ONLY,
        timeout_s=20,
    )


# --- system_logs ------------------------------------------------------------

# The complete list of commands this tool can ever run. The model can't add to it.
_FAILED_UNITS: Sequence[str] = ("systemctl", "list-units", "--failed", "--no-pager", "--plain", "--no-legend")


def _journal_argv(minutes: int, lines: int) -> list[str]:
    return ["journalctl", "--priority=err", f"--since=-{minutes}min", f"--lines={lines}",
            "--no-pager", "--output=json", "--output-fields=MESSAGE,_SYSTEMD_UNIT,SYSLOG_IDENTIFIER,PRIORITY"]


class LogsInput(ToolInput):
    since_minutes: int = Field(60, ge=1, le=1440, description="How far back to read errors.")
    max_entries: int = Field(40, ge=1, le=200)


class LogEntry(ToolOutput):
    source: str
    message: str


class LogsOutput(ToolOutput):
    available: bool  # False on systems without systemd/journald (or no permission)
    failed_units: list[str]
    errors: list[LogEntry]
    note: str | None = None


def make_system_logs(runner: CommandRunner = subprocess_runner) -> ToolSpec[LogsInput, LogsOutput]:
    def system_logs(inp: LogsInput) -> LogsOutput:
        if not (shutil.which("journalctl") and shutil.which("systemctl")):
            return LogsOutput(available=False, failed_units=[], errors=[], note="systemd tools not found on this system")
        units = runner(_FAILED_UNITS, "", 10)
        failed = [line.split()[0] for line in units.stdout.splitlines() if line.strip()][:30]
        res = runner(_journal_argv(inp.since_minutes, inp.max_entries * 3), "", 15)
        errors: list[LogEntry] = []
        seen: set[tuple[str, str]] = set()
        for line in res.stdout.splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = rec.get("MESSAGE")
            if not isinstance(msg, str):  # journald stores binary messages as byte arrays
                continue
            src = rec.get("_SYSTEMD_UNIT") or rec.get("SYSLOG_IDENTIFIER") or "unknown"
            key = (src, msg[:120])
            if key in seen:  # collapse repeated errors
                continue
            seen.add(key)
            errors.append(LogEntry(source=src, message=msg[:400]))
            if len(errors) >= inp.max_entries:
                break
        note = None
        if res.returncode != 0 and not errors:
            note = "journal not readable: add your user to the 'systemd-journal' group to see system logs"
        return LogsOutput(available=True, failed_units=failed, errors=errors, note=note)

    return ToolSpec(
        name="system_logs",
        description="Failed systemd services and recent error-level journal entries on THIS machine. "
        "Logs can contain private data, so this needs human approval. Messages are de-duplicated and redacted.",
        input_model=LogsInput,
        output_model=LogsOutput,
        func=system_logs,
        risk=Risk.SENSITIVE,
        timeout_s=30,
    )
