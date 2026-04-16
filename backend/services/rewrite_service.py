from __future__ import annotations

from backend.prompts.rag_prompt import (
    REWRITE_SYSTEM_PROMPT,
    REWRITE_USER_PROMPT_TEMPLATE,
)
from backend.services.llm_service import LLMService


class RewriteService:
    def __init__(self) -> None:
        self.llm_service = LLMService()

    def rewrite(self, question: str) -> str:
        user_prompt = REWRITE_USER_PROMPT_TEMPLATE.format(question=question)

        rewritten = self.llm_service.ask(
            system_prompt=REWRITE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        rewritten = (rewritten or "").strip()
        if not rewritten:
            return question

        # 避免模型输出多余说明
        first_line = rewritten.splitlines()[0].strip()
        return first_line or question