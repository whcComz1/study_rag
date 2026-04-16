from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from backend.graph.state import RAGState
from backend.graph.nodes import (
    initialize_query_node,
    retrieve_chunks_node,
    build_context_node,
    grade_retrieval_node,
    rewrite_question_node,
    generate_answer_node,
    should_rewrite_after_grade,
)


def build_rag_graph():
    graph = StateGraph(RAGState)

    graph.add_node("initialize_query", initialize_query_node)
    graph.add_node("retrieve_chunks", retrieve_chunks_node)
    graph.add_node("build_context", build_context_node)
    graph.add_node("grade_retrieval", grade_retrieval_node)
    graph.add_node("rewrite_question", rewrite_question_node)
    graph.add_node("generate_answer", generate_answer_node)

    graph.add_edge(START, "initialize_query")
    graph.add_edge("initialize_query", "retrieve_chunks")
    graph.add_edge("retrieve_chunks", "build_context")
    graph.add_edge("build_context", "grade_retrieval")

    graph.add_conditional_edges(
        "grade_retrieval",
        should_rewrite_after_grade,
        {
            "rewrite": "rewrite_question",
            "answer": "generate_answer",
        },
    )

    graph.add_edge("rewrite_question", "retrieve_chunks")
    graph.add_edge("generate_answer", END)

    return graph.compile()


rag_graph = build_rag_graph()