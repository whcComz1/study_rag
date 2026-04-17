from __future__ import annotations

from typing import TypedDict, Any


class RAGState(TypedDict, total=False):
    # 用户原始问题
    question: str

    # 当前实际用于检索的问题（保持单个字符串）
    current_question: str

    # 多查询扩展结果
    expanded_questions: list[str]

    # 改写后的问题
    rewritten_question: str

    # 改写次数
    rewrite_count: int

    # 检索命中
    retrieved_hits: list[dict[str, Any]]

    # 中间上下文单元
    chunk_map: dict[str, Any]

    # 给 LLM 的上下文字符串
    context: str

    # grader 判断结果：yes / no
    grade_decision: str

    # 最终答案
    answer: str

    # 检索模式
    retrieval_mode: str