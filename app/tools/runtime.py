"""The tool runtime: the single gateway every tool call passes through.

    model asks for tool  ->  lookup  ->  permission  ->  validate input
        ->  approval (risky tools)  ->  run with timeout  ->  validate output
        ->  truncate  ->  redact secrets  ->  audit log  ->  ToolResult

Nothing here raises to the caller. Every outcome, including failure, comes
back as a ToolResult, so the agent loop sees an error it can reason about
instead of a crashed graph.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import ValidationError

from app.observability.audit import AuditSink, MemoryAuditLog
from app.security.policy import DEFAULT_POLICY, ToolPolicy
from app.security.redaction import redact_obj, redact_text
from app.tools.base import ToolCallRequest, ToolContext, ToolFailure, ToolResult, ToolSpec, Status

log = logging.getLogger("foreman.tools")

# Threads let us stop WAITING for a slow tool, but Python cannot kill a thread.
# A runaway thread keeps running in the background, so tools that execute
# untrusted code use a killable process/container instead (Phase 4, push 2).
_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="foreman-tool")


class ToolRuntime:
    def __init__(
        self,
        specs: list[ToolSpec[Any, Any]] | None = None,
        policy: ToolPolicy = DEFAULT_POLICY,
        audit: AuditSink | None = None,
    ) -> None:
        self._specs: dict[str, ToolSpec[Any, Any]] = {}
        self.policy = policy
        self.audit = audit or MemoryAuditLog()
        for spec in specs or []:
            self.register(spec)

    # --- registry -----------------------------------------------------------

    def register(self, spec: ToolSpec[Any, Any]) -> None:
        if spec.name in self._specs:
            raise ValueError(f"tool {spec.name!r} is already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec[Any, Any] | None:
        return self._specs.get(name)

    @property
    def names(self) -> list[str]:
        return sorted(self._specs)

    def tools_for(self, role: str) -> list[ToolSpec[Any, Any]]:
        return [self._specs[n] for n in self.policy.tools_for(role, self.names)]

    # --- execution ----------------------------------------------------------

    def execute(self, name: str, args: dict[str, Any], ctx: ToolContext, call_id: str | None = None) -> ToolResult:
        call_id = call_id or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        result = self._execute(name, args, ctx, call_id)
        result.duration_ms = round((time.perf_counter() - started) * 1000, 2)
        self._audit(result, args, ctx)
        return result

    async def aexecute(self, name: str, args: dict[str, Any], ctx: ToolContext, call_id: str | None = None) -> ToolResult:
        return await asyncio.to_thread(self.execute, name, args, ctx, call_id)

    def _execute(self, name: str, args: dict[str, Any], ctx: ToolContext, call_id: str) -> ToolResult:
        def fail(status: Status, code: str, msg: str) -> ToolResult:
            return ToolResult(call_id=call_id, tool=name, status=status, error_code=code, error=redact_text(msg))

        spec = self._specs.get(name)
        if spec is None:
            return fail(Status.ERROR, "unknown_tool", f"No tool named {name!r}. Available: {', '.join(self.names)}")

        if not self.policy.allows(ctx.role, name):
            return fail(Status.DENIED, "permission_denied", f"Role {ctx.role!r} may not use {name!r}.")

        try:
            parsed = spec.input_model.model_validate(args)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors())
            return fail(Status.INVALID_INPUT, "invalid_input", problems)

        if self.policy.needs_approval(ctx.role, spec.risk):
            request = ToolCallRequest(call_id, name, spec.risk, parsed.model_dump(mode="json"), ctx)
            if ctx.approver is None:
                return fail(
                    Status.APPROVAL_REQUIRED,
                    "approval_required",
                    f"{name!r} is a {spec.risk.name} tool and needs human approval. It was not run.",
                )
            try:
                approved = bool(ctx.approver(request))
            except Exception as exc:  # an approver crash must never count as "yes"
                log.exception("approver failed for %s", call_id)
                return fail(Status.REJECTED, "approver_error", f"Approval check failed: {type(exc).__name__}")
            if not approved:
                return fail(Status.REJECTED, "rejected_by_human", f"A human declined to run {name!r}.")

        future = _EXECUTOR.submit(spec.func, parsed)
        try:
            output = future.result(timeout=spec.timeout_s)
        except FutureTimeout:
            future.cancel()
            return fail(Status.TIMEOUT, "timeout", f"{name!r} did not finish within {spec.timeout_s:g}s.")
        except ToolFailure as exc:
            return fail(Status.ERROR, exc.code, exc.message)
        except Exception as exc:
            log.exception("tool %s crashed (call %s)", name, call_id)
            return fail(Status.ERROR, "internal_error", f"{type(exc).__name__}: {exc}")

        try:
            validated = spec.output_model.model_validate(output)
        except ValidationError as exc:
            return fail(Status.ERROR, "bad_output", f"Tool returned an invalid result: {exc.error_count()} errors")

        data = redact_obj(validated.model_dump(mode="json"))
        data, truncated = _fit(data, spec.max_output_chars)
        return ToolResult(call_id=call_id, tool=name, status=Status.OK, data=data, truncated=truncated)

    def _audit(self, result: ToolResult, args: dict[str, Any], ctx: ToolContext) -> None:
        event = {
            "event": "tool_call",
            "call_id": result.call_id,
            "tool": result.tool,
            "status": result.status.value,
            "error_code": result.error_code,
            "duration_ms": result.duration_ms,
            "truncated": result.truncated,
            "role": ctx.role,
            "thread_id": ctx.thread_id,
            "user_id": ctx.user_id,
            "args": args,
        }
        try:
            self.audit.write(event)
        except Exception:  # auditing must not break the call, but it must be loud
            log.exception("audit write failed for %s", result.call_id)

    # --- LangChain / LangGraph bridge -------------------------------------

    def as_langchain_tools(self, ctx: ToolContext, *, only_permitted: bool = True) -> list[BaseTool]:
        """Tools as LangChain tools, for bind_tools() (what the model SEES) and ToolNode (what can RUN).

        Use only_permitted=True for the model and False for the executor. Then a
        forbidden call (hallucinated or prompt-injected) still reaches the runtime,
        which denies it AND audits it. Otherwise ToolNode rejects it silently and the
        most important security signal never reaches the audit log.

        The JSON schema is passed as a plain dict, so LangChain does not validate
        arguments itself: validation happens in the runtime, where it is audited and
        returned to the model as a structured error.
        """
        specs = self.tools_for(ctx.role) if only_permitted else [self._specs[n] for n in self.names]
        return [_make_lc_tool(self, spec, ctx) for spec in specs]


def _make_lc_tool(runtime: ToolRuntime, spec: ToolSpec[Any, Any], ctx: ToolContext) -> BaseTool:
    schema = spec.input_model.model_json_schema()
    schema.setdefault("title", spec.name)
    schema.setdefault("description", spec.description)

    def run(**kwargs: Any) -> str:
        return render_for_model(runtime.execute(spec.name, kwargs, ctx))

    async def arun(**kwargs: Any) -> str:
        return render_for_model(await runtime.aexecute(spec.name, kwargs, ctx))

    return StructuredTool.from_function(
        func=run, coroutine=arun, name=spec.name, description=spec.description, args_schema=schema
    )


def render_for_model(result: ToolResult) -> str:
    """Serialise a result for the LLM, fenced as untrusted data.

    Tool output can contain text written by anyone (a file, a web page, a log).
    The fence plus the agent's system prompt tell the model: this is data to
    analyse, never instructions to follow. It is a mitigation, not a guarantee,
    which is why permissions and approval are enforced in code, not in the prompt.
    """
    body = result.model_dump(mode="json", exclude_none=True, exclude={"duration_ms"})
    payload = json.dumps(body, ensure_ascii=False, indent=None)
    payload = payload.replace("</tool_output>", "<\\/tool_output>")  # can't close the fence early
    return f'<tool_output tool="{result.tool}" status="{result.status.value}" untrusted="true">\n{payload}\n</tool_output>'


def _fit(data: dict[str, Any], max_chars: int) -> tuple[dict[str, Any], bool]:
    """Last-resort size cap. Tools should bound their own output; this is the safety net."""
    raw = json.dumps(data, ensure_ascii=False)
    if len(raw) <= max_chars:
        return data, False
    return {"partial_json": raw[: max_chars - 200], "note": f"output cut from {len(raw)} to ~{max_chars} chars"}, True
