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

        first_line = rewritten.splitlines()[0].strip()
        return first_line or question

    def multi_query_rewrite(self, question: str) -> list[str]:
        """
        生成多个查询（Multi-Query）
        """
        system_prompt = """你是一个查询扩展助手。
你的任务是为用户问题生成多个适合检索的改写版本。

要求：
1. 保持原问题语义不变。
2. 尽量补充同义词、术语、关键词。
3. 每行输出一个查询。
4. 只输出查询，不要解释。
5. 一共输出3行。"""

        user_prompt = f"""原始问题：
{question}

请生成 3 个适合检索的不同表达版本。"""

        response = self.llm_service.ask(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        lines = [(line or "").strip() for line in (response or "").splitlines()]
        queries = [line for line in lines if line]

        deduped: list[str] = []
        seen = {question.strip()}
        for q in queries:
            if q not in seen:
                deduped.append(q)
                seen.add(q)

        return [question] + deduped[:3]