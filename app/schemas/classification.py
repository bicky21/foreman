"""Structured output schema for the LLM classifier.

The Pydantic model is turned into a JSON schema and sent to Ollama, which
constrains generation so the reply is valid JSON of exactly this shape.
Pydantic then validates it - wrong types or values raise instead of slipping through.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TaskClassification(BaseModel):
    category: Literal["research", "coding", "security", "support", "unknown"] = Field(
        description="Which specialist should handle the task."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="0 = guessing, 1 = certain.")
    reason: str = Field(max_length=200, description="One short sentence explaining the choice.")
