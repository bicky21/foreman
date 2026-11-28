"""Graph state for the Foreman orchestrator.

The state is the single shared object every node reads from and writes to.
Nodes never mutate it directly - they RETURN a partial dict, and LangGraph
merges that update into the state using each key's reducer.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

Category = Literal["research", "coding", "security", "support", "unknown"]


class ForemanState(TypedDict, total=False):
    # Input - set by the caller.
    task: str

    # Written by the classifier node.
    category: Category
    confidence: float

    # Written by whichever agent handled the task.
    agent: str
    result: str

    # Execution trace. The reducer `operator.add` means updates are
    # APPENDED (old_list + new_list) instead of replacing the list.
    trace: Annotated[list[str], operator.add]
