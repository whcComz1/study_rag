"""
LangGraph RAG 工作流编排
定义问答流程的节点和边，构建完整的 RAG 图
"""
from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from backend.graph.state import RAGState  # 工作流状态定义
from backend.graph.nodes import (
    embed_query_node,        # 节点1：问题向量化
    retrieve_chunks_node,    # 节点2：向量检索
    build_context_node,      # 节点3：构建上下文
    generate_answer_node,    # 节点4：生成答案
)

# 创建状态图构建器
graph_builder = StateGraph(RAGState)

# 添加四个处理节点
graph_builder.add_node("embed_query", embed_query_node)      # 将问题转为向量
graph_builder.add_node("retrieve_chunks", retrieve_chunks_node)  # 检索相似向量
graph_builder.add_node("build_context", build_context_node)      # 构建检索上下文
graph_builder.add_node("generate_answer", generate_answer_node)  # 生成最终答案

# 定义节点之间的执行顺序（线性流程）
graph_builder.add_edge(START, "embed_query")                    # 开始 → 向量化
graph_builder.add_edge("embed_query", "retrieve_chunks")        # 向量化 → 检索
graph_builder.add_edge("retrieve_chunks", "build_context")      # 检索 → 构建上下文
graph_builder.add_edge("build_context", "generate_answer")      # 构建上下文 → 生成答案
graph_builder.add_edge("generate_answer", END)                  # 生成答案 → 结束

# 编译图，生成可执行的工作流
rag_graph = graph_builder.compile()