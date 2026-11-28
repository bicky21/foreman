"""The tool contract: what every Foreman tool must declare.

A tool is NOT just a Python function. In production it is a function plus a
policy: typed input, typed output, a risk level, a time budget and an output
budget. The runtime (app/tools/runtime.py) enforces all of it, so individual
tools stay small and can't forget a safety check.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict


class Risk(IntEnum):
    """Ordered so policies can say 'auto-approve up to READ_ONLY'."""

    READ_ONLY = 0  # reads data inside the workspace / system, no side effects
    SENSITIVE = 1  # runs code, calls the network, reads beyond the workspace
    DESTRUCTIVE = 2  # writes, deletes, changes system state


class Status(StrEnum):
    OK = "ok"
    ERROR = "error"  # tool ran and failed (bad file, parse error...)
    INVALID_INPUT = "invalid_input"  # arguments failed schema validation
    DENIED = "denied"  # caller's role may not use this tool
    APPROVAL_REQUIRED = "approval_required"  # risky call, no human approval yet
    REJECTED = "rejected"  # a human said no
    TIMEOUT = "timeout"


class ToolInput(BaseModel):
    """Base for tool inputs. Unknown fields are rejected: the model can't smuggle extras."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ToolOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolFailure(Exception):
    """Raise inside a tool for an expected failure. `code` is machine-readable for the model."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ToolContext:
    """Who is calling, and on whose behalf. Passed to the runtime on every call."""

    role: str  # agent or user role, checked against the policy
    thread_id: str = "default"
    user_id: str = "local"
    # Called for risky tools. Returns True to approve. None = no human available.
    # Phase 7 replaces this with a LangGraph interrupt.
    approver: Callable[[ToolCallRequest], bool] | None = None


@dataclass(frozen=True)
class ToolCallRequest:
    call_id: str
    tool: str
    risk: Risk
    args: dict[str, Any]
    context: ToolContext


InT = TypeVar("InT", bound=ToolInput)
OutT = TypeVar("OutT", bound=ToolOutput)


@dataclass(frozen=True)
class ToolSpec(Generic[InT, OutT]):
    name: str
    description: str  # written for the LLM: when to use it, what it returns
    input_model: type[InT]
    output_model: type[OutT]
    func: Callable[[InT], OutT]
    risk: Risk = Risk.READ_ONLY
    timeout_s: float = 15.0
    max_output_chars: int = 12_000
    tags: frozenset[str] = field(default_factory=frozenset)


class ToolResult(BaseModel):
    """What the runtime returns for every call, success or not."""

    call_id: str
    tool: str
    status: Status
    data: dict[str, Any] | None = None
    error_code: str | None = None
    error: str | None = None
    duration_ms: float = 0.0
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.status is Status.OK
