"""
问答 API 路由
处理用户提问请求，调用 RAG 工作流生成回答
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

# 导入自己写的 RAG 智能工作流（用来生成答案）
from backend.graph.rag_graph import rag_graph

from backend.schemas.chat import ChatRequest, ChatResponse  # 请求/响应数据模型

router = APIRouter()


@router.post("/ask", response_model=ChatResponse)
def ask_question(req: ChatRequest):
    """
    问答接口：接收用户问题，返回 RAG 生成的答案
    
    Args:
        req: 包含用户问题的请求对象
        
    Returns:
        包含答案、上下文和检索结果的响应对象
    """
    # strip()去除头尾空格
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # 调用 LangGraph 工作流执行完整的 RAG 流程
    result = rag_graph.invoke({"question": question})

    return ChatResponse(
        question=question,
        context=result.get("context", ""),  # 检索到的参考资料
        answer=result.get("answer", ""),  # LLM 生成的答案
        retrieved_hits=result.get("retrieved_hits", []),  # 向量检索结果
    )