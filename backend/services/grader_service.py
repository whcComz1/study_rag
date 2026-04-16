from __future__ import annotations

import json
import re

from backend.prompts.rag_prompt import (
    GRADER_SYSTEM_PROMPT,
    GRADER_USER_PROMPT_TEMPLATE,
)
from backend.services.llm_service import LLMService


class GraderService:
    def __init__(self) -> None:
        self.llm_service = LLMService()

    def grade(self, question: str, context: str) -> str:
        """
        返回:
            "yes" 或 "no"
        """
        user_prompt = GRADER_USER_PROMPT_TEMPLATE.format(
            question=question,
            context=context,
        )

        raw = self.llm_service.ask(
            system_prompt=GRADER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        decision = self._parse_binary_score(raw)
        return decision

    @staticmethod
    def _parse_binary_score(text: str) -> str:
        """
        尽量鲁棒地解析:
        {"binary_score":"yes"}
        """
        if not text:
            return "no"

        text = text.strip()

        # 优先找 JSON
        try:
            data = json.loads(text)
            value = str(data.get("binary_score", "")).strip().lower()
            if value in {"yes", "no"}:
                return value
        except Exception:
            pass

        # 再尝试正则抽取
        match = re.search(r'"?binary_score"?\s*:\s*"?(yes|no)"?', text, re.IGNORECASE)
        if match:
            return match.group(1).lower()

        lowered = text.lower()
        if "yes" in lowered:
            return "yes"
        return "no"