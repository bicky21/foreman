"""run_python: execute untrusted Python inside a locked-down, killable Docker container.

Why Docker and not exec()/subprocess: model-written code is untrusted code.
A thread can't be killed and a plain subprocess shares your filesystem,
network and user. A container gives every run:

  --network none            no exfiltration, no downloads
  --read-only + tmpfs /tmp  can't modify the image; scratch space is RAM, size-capped
  --memory / --memory-swap  hard RAM cap (OOM-killed past it), no swap escape
  --cpus / --pids-limit     no CPU hogging, no fork bombs
  --cap-drop ALL            no Linux capabilities (raw sockets, mount, chown...)
  --security-opt no-new-privileges   setuid binaries can't escalate
  --user 65534:65534        runs as 'nobody', not root
  workspace mounted :ro     code can READ project files, never change them
  named container           on timeout we `docker kill` it: a real stop, unlike threads

Risk is SENSITIVE: every run needs human approval unless a role is trusted.
"""

from __future__ import annotations

import subprocess
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field

from app.tools.base import Risk, ToolFailure, ToolInput, ToolOutput, ToolSpec
from app.tools.workspace import Workspace

MAX_CODE_CHARS = 20_000
# This is /tmp INSIDE the container (a size-capped RAM disk), never the host's /tmp,
# so bandit's B108 (insecure temp dir) does not apply.
CONTAINER_TMP = "/tmp"  # nosec B108
MAX_STREAM_CHARS = 8_000


@dataclass(frozen=True)
class SandboxConfig:
    image: str = "python:3.12-slim"
    memory_mb: int = 256
    cpus: float = 1.0
    pids: int = 64
    tmpfs_mb: int = 64
    docker_bin: str = "docker"


@dataclass(frozen=True)
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


# A function that runs argv with stdin and a timeout. Swappable so tests don't need Docker.
CommandRunner = Callable[[Sequence[str], str, float], CmdResult]


def subprocess_runner(argv: Sequence[str], stdin: str, timeout: float) -> CmdResult:
    try:
        p = subprocess.run(list(argv), input=stdin, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        return CmdResult(-1, _decode(exc.stdout), _decode(exc.stderr), timed_out=True)
    except FileNotFoundError as exc:
        raise ToolFailure("docker_missing", f"'{argv[0]}' not found. Install Docker to use run_python.") from exc
    return CmdResult(p.returncode, p.stdout, p.stderr)


def _decode(b: bytes | str | None) -> str:
    if b is None:
        return ""
    return b if isinstance(b, str) else b.decode("utf-8", "replace")


def build_docker_argv(cfg: SandboxConfig, name: str, workspace: Path | None) -> list[str]:
    argv = [
        cfg.docker_bin, "run", "--rm", "-i",
        "--name", name,
        "--network", "none",
        "--read-only",
        "--tmpfs", f"{CONTAINER_TMP}:rw,nosuid,nodev,size={cfg.tmpfs_mb}m",
        "--memory", f"{cfg.memory_mb}m",
        "--memory-swap", f"{cfg.memory_mb}m",
        "--cpus", str(cfg.cpus),
        "--pids-limit", str(cfg.pids),
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTHONUNBUFFERED=1",
        "--env", f"HOME={CONTAINER_TMP}",
        "--workdir", CONTAINER_TMP,
    ]
    if workspace is not None:
        argv += ["--volume", f"{workspace}:/workspace:ro"]
    argv += [cfg.image, "python", "-I", "-"]  # -I: isolated mode, ignore env/site; code arrives on stdin
    return argv


class RunPythonInput(ToolInput):
    code: str = Field(description="Python 3.12 source to run. Print results to stdout. No network; "
                      "workspace files are readable (read-only) under /workspace.")
    timeout_s: int = Field(10, ge=1, le=60, description="Wall-clock limit in seconds.")


class RunPythonOutput(ToolOutput):
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    oom_killed: bool
    stdout_truncated: bool
    stderr_truncated: bool


def _cap(text: str) -> tuple[str, bool]:
    if len(text) <= MAX_STREAM_CHARS:
        return text, False
    half = MAX_STREAM_CHARS // 2
    return f"{text[:half]}\n... [{len(text) - MAX_STREAM_CHARS} chars cut] ...\n{text[-half:]}", True


def make_run_python(
    ws: Workspace | None,
    cfg: SandboxConfig = SandboxConfig(),
    runner: CommandRunner = subprocess_runner,
) -> ToolSpec[RunPythonInput, RunPythonOutput]:
    def run_python(inp: RunPythonInput) -> RunPythonOutput:
        if len(inp.code) > MAX_CODE_CHARS:
            raise ToolFailure("code_too_long", f"Code is {len(inp.code)} chars; limit is {MAX_CODE_CHARS}.")
        check = runner([cfg.docker_bin, "image", "inspect", "--format", "{{.Id}}", cfg.image], "", 15)
        if check.returncode != 0:
            raise ToolFailure("sandbox_image_missing", f"Sandbox image {cfg.image!r} not found. Run: docker pull {cfg.image}")

        name = f"foreman-sbx-{uuid.uuid4().hex[:12]}"
        argv = build_docker_argv(cfg, name, ws.root if ws else None)
        res = runner(argv, inp.code, float(inp.timeout_s) + 5)  # +5s for container start-up
        if res.timed_out:
            runner([cfg.docker_bin, "kill", name], "", 10)  # the real stop; --rm then removes it
        if res.returncode == 125 and not res.timed_out:  # docker itself failed (daemon down, bad flag...)
            raise ToolFailure("sandbox_unavailable", f"Docker could not start the sandbox: {res.stderr.strip()[:500]}")

        out, out_cut = _cap(res.stdout)
        err, err_cut = _cap(res.stderr)
        return RunPythonOutput(
            exit_code=res.returncode,
            stdout=out,
            stderr=err,
            timed_out=res.timed_out,
            oom_killed=res.returncode == 137 and not res.timed_out,  # SIGKILL from the memory cgroup
            stdout_truncated=out_cut,
            stderr_truncated=err_cut,
        )

    return ToolSpec(
        name="run_python",
        description="Run Python code in an isolated Docker sandbox (no network, 256 MB RAM, read-only "
        "workspace at /workspace, runs as nobody). Returns exit code, stdout and stderr. Needs human approval.",
        input_model=RunPythonInput,
        output_model=RunPythonOutput,
        func=run_python,
        risk=Risk.SENSITIVE,
        timeout_s=90,  # outer safety net; the inner per-call timeout is enforced by docker kill
        max_output_chars=20_000,
        tags=frozenset({"executes_code"}),
    )
