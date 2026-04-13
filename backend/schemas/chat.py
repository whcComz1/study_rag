from __future__ import annotations

from pydantic import BaseModel
from typing import Any


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    question: str
    context: str
    answer: str
    retrieved_hits: list[dict[str, Any]]