from __future__ import annotations

from backend.graph.state import RAGState
from backend.prompts.rag_prompt import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from backend.services.llm_service import LLMService
from backend.services.retrieval_service import RetrievalService
from backend.services.grader_service import GraderService
from backend.services.rewrite_service import RewriteService
from backend.config import TOP_K

retrieval_service = RetrievalService()
llm_service = LLMService()
grader_service = GraderService()
rewrite_service = RewriteService()


def initialize_query_node(state: RAGState) -> RAGState:
    """
    初始化当前问题
    """
    question = state["question"]
    return {
        "current_question": question,
        "rewrite_count": 0,
    }


def retrieve_chunks_node(state: RAGState) -> RAGState:
    """
    当前问题检索（支持单 query + 多 query）
    """
    expanded_questions = state.get("expanded_questions")
    current_question = state["current_question"]

    all_hits = []
    all_units = []
    retrieval_mode = None

    # 多 query 检索
    if expanded_questions:
        for q in expanded_questions:
            hits, units, mode = retrieval_service.retrieve(
                question=q,
                top_k=TOP_K,
            )
            all_hits.extend(hits)
            all_units.extend(units)
            retrieval_mode = mode
    else:
        hits, units, retrieval_mode = retrieval_service.retrieve(
            question=current_question,
            top_k=TOP_K,
        )
        all_hits = hits
        all_units = units

    # 去重
    seen = set()
    dedup_hits = []
    for h in all_hits:
        key = (h.get("doc_id"), h.get("chunk_index"))
        if key in seen:
            continue
        seen.add(key)
        dedup_hits.append(h)

    return {
        "retrieved_hits": dedup_hits,
        "chunk_map": {
            "merged_context_units": all_units
        },
        "retrieval_mode": retrieval_mode,
    }


def build_context_node(state: RAGState) -> RAGState:
    """
    构建给 LLM / grader 使用的 context
    """
    merged_context_units = state["chunk_map"]["merged_context_units"]
    context = retrieval_service.build_context(merged_context_units)
    return {"context": context}


def grade_retrieval_node(state: RAGState) -> RAGState:
    """
    判断当前检索结果是否足够回答问题
    """
    original_question = state["question"]
    context = state["context"]

    decision = grader_service.grade(
        question=original_question,
        context=context,
    )

    return {
        "grade_decision": decision
    }


def rewrite_question_node(state: RAGState) -> RAGState:
    """
    当前检索结果不够好时，对问题进行多查询扩展（Multi-Query）
    """
    original_question = state["question"]
    rewrite_count = int(state.get("rewrite_count", 0))

    queries = rewrite_service.multi_query_rewrite(original_question)

    return {
        "rewritten_question": "\n".join(queries),
        "current_question": original_question,   # 仍然保持字符串
        "expanded_questions": queries,           # 多查询单独存
        "rewrite_count": rewrite_count + 1,
    }


def multi_query_rewrite(self, question: str) -> list[str]:
    """
    生成多个查询（Multi-Query）
    """
    prompt = f"""
为下面问题生成3个不同表达，用于检索：

问题：{question}

要求：
- 保持语义一致
- 使用不同关键词
- 每行一个
"""

    response = self.llm.ask(prompt)

    queries = [q.strip() for q in response.split("\n") if q.strip()]

    return [question] + queries[:3]


def generate_answer_node(state: RAGState) -> RAGState:
    """
    基于最终 context 回答
    """
    user_prompt = USER_PROMPT_TEMPLATE.format(
        question=state["question"],
        context=state["context"],
    )

    answer = llm_service.ask(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )

    return {"answer": answer}


def should_rewrite_after_grade(state: RAGState) -> str:
    """
    条件路由：
    - 如果检索结果足够相关 -> answer
    - 如果不够相关且还没改写过 -> rewrite
    - 如果已经改写过一次还不够相关 -> answer
      （避免无限循环）
    """
    decision = state.get("grade_decision", "no")
    rewrite_count = int(state.get("rewrite_count", 0))

    if decision == "yes":
        return "answer"

    if rewrite_count >= 1:
        return "answer"

    return "rewrite"