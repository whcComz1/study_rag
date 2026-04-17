"""
问答 API 路由
处理用户提问请求，调用 RAG 工作流生成回答
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

# 导入自己写的 RAG 智能工作流（用来生成答案）
from backend.graph.rag_graph import rag_graph
from backend.schemas.chat import AskResponse, AskRequest

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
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

    return AskResponse(
        question=question,
        current_question=result.get("current_question"),
        expanded_questions=result.get("expanded_questions"),
        rewritten_question=result.get("rewritten_question"),
        rewrite_count=result.get("rewrite_count", 0),
        grade_decision=result.get("grade_decision"),
        context=result.get("context", ""),
        answer=result.get("answer", ""),
        retrieved_hits=result.get("retrieved_hits", []),
        retrieval_mode=result.get("retrieval_mode"),
    )