from pydantic import BaseModel
from typing import Any


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    question: str
    current_question: str | None = None
    expanded_questions: list[str] | None = None
    rewritten_question: str | None = None
    rewrite_count: int = 0
    grade_decision: str | None = None
    context: str
    answer: str
    retrieved_hits: list[dict[str, Any]]
    retrieval_mode: str | None = None