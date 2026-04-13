"""
LangGraph 工作流节点定义
实现 RAG 问答的四个核心处理步骤

当前版本适配：
1. Milvus 检索叶子块（L3）
2. RetrievalService 内部把叶子块回溯到父块（L2/L1）
3. build_context_node 使用 merged_context_units 构建上下文
"""

from __future__ import annotations

from backend.graph.state import RAGState
from backend.prompts.rag_prompt import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from backend.services.embedding_service import EmbeddingService
from backend.services.llm_service import LLMService
from backend.services.milvus_service import MilvusService
from backend.services.postgres_service import PostgresService
from backend.services.retrieval_service import RetrievalService
from backend.config import TOP_K

# 全局服务实例
embedding_service = EmbeddingService()
milvus_service = MilvusService()
postgres_service = PostgresService()
retrieval_service = RetrievalService()
llm_service = LLMService()


def embed_query_node(state: RAGState) -> RAGState:
    """
    节点1：把用户问题转成向量
    """
    question = state["question"]
    query_vector = embedding_service.embed_query(question)
    return {"query_vector": query_vector}


def retrieve_chunks_node(state: RAGState) -> RAGState:
    """
    节点2：检索相关内容

    注意：
    这里必须返回带有 merged_context_units 的结构，
    否则 build_context_node 会报 KeyError。
    """
    question = state["question"]

    # RetrievalService 返回：
    # 1. hits: 原始叶子块命中结果
    # 2. merged_context_units: 回父块、去重、压缩后的上下文单元
    hits, merged_context_units = retrieval_service.retrieve(
        question=question,
        top_k=TOP_K,
    )

    return {
        "retrieved_hits": hits,
        "chunk_map": {
            "merged_context_units": merged_context_units
        },
    }


def build_context_node(state: RAGState) -> RAGState:
    """
    节点3：把合并后的父块上下文格式化成字符串
    """
    merged_context_units = state["chunk_map"]["merged_context_units"]
    context = retrieval_service.build_context(merged_context_units)
    return {"context": context}


def generate_answer_node(state: RAGState) -> RAGState:
    """
    节点4：调用 LLM 生成最终答案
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