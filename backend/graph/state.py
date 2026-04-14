"""
LangGraph 工作流状态定义
定义 RAG 问答过程中各节点间传递的数据结构
"""
from __future__ import annotations

from typing import Any, TypedDict


class RAGState(TypedDict, total=False):
    """
    RAG 工作流状态类
    total=False 表示所有字段都是可选的，节点可以只更新部分字段
    
    属性说明：
        question: 用户提出的问题
        query_vector: 问题的向量表示（由 embedding 模型生成）
        retrieved_hits: 从 Milvus 检索到的向量匹配结果
        chunk_map: 从 PostgreSQL 获取的完整文本块映射 {pg_chunk_id: chunk_data}
        context: 拼接后的检索上下文（用于 LLM 生成）
        answer: LLM 生成的最终答案
    """
    question: str  # 用户问题
    query_vector: list[float]  # 问题的向量表示
    retrieved_hits: list[dict[str, Any]]  # 检索到的向量匹配结果 表示字典的key是str，val可以是任何类型
    chunk_map: dict[int, dict[str, Any]]  # 从 PostgreSQL 获取的完整文本块
    context: str  # 拼接后的上下文
    answer: str  # LLM 生成的答案