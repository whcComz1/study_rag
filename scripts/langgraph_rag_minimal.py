from __future__ import annotations

import os
from typing import Any, TypedDict

import psycopg2
from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

# =========================
# Local cache config
# =========================
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = r"D:\hf_cache\sentence_transformers"

# =========================
# Env / LLM config
# =========================
_ = load_dotenv()

llm = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="qwen-plus",
    temperature=0.7,
)

# =========================
# PostgreSQL config
# =========================
PG_CONFIG = {
    "host": "192.168.100.128",
    "port": 5432,
    "dbname": "study_rag",
    "user": "raguser",
    "password": "ragpass",
}

# =========================
# Milvus config
# =========================
MILVUS_CONFIG = {
    "host": "192.168.100.128",
    "port": "19530",
    "collection_name": "learning_chunks",
}

# =========================
# Embedding config
# =========================
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
EMBEDDING_DEVICE = "cpu"
NORMALIZE_EMBEDDINGS = True
TOP_K = 3


# =========================
# State
# =========================
class RAGState(TypedDict, total=False):
    question: str
    query_vector: list[float]
    retrieved_hits: list[dict[str, Any]]
    chunk_map: dict[int, dict[str, Any]]
    context: str
    answer: str


# =========================
# Services
# =========================
class EmbeddingService:
    def __init__(self, model_name: str, device: str = "cpu", normalize_embeddings: bool = True):
        self.model = SentenceTransformer(model_name, device=device)
        self.normalize_embeddings = normalize_embeddings

    def embed_query(self, query: str) -> list[float]:
        clean_query = " ".join(query.strip().split())
        vec = self.model.encode(
            clean_query,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vec.tolist()


embedding_service = EmbeddingService(
    model_name=EMBEDDING_MODEL_NAME,
    device=EMBEDDING_DEVICE,
    normalize_embeddings=NORMALIZE_EMBEDDINGS,
)


def get_pg_connection():
    return psycopg2.connect(
        host=PG_CONFIG["host"],
        port=PG_CONFIG["port"],
        dbname=PG_CONFIG["dbname"],
        user=PG_CONFIG["user"],
        password=PG_CONFIG["password"],
    )


def fetch_chunks_by_pg_ids(conn, pg_chunk_ids: list[int]) -> dict[int, dict[str, Any]]:
    if not pg_chunk_ids:
        return {}

    sql = """
    SELECT
        c.id AS chunk_id,
        c.doc_id,
        c.chunk_index,
        c.text,
        c.page_no,
        c.section_title,
        c.milvus_chunk_id,
        d.filename,
        d.source_type,
        d.category,
        d.title
    FROM chunks c
    JOIN documents d ON c.doc_id = d.id
    WHERE c.id = ANY(%s);
    """

    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(sql, (pg_chunk_ids,))
        rows = cur.fetchall()

    return {int(row["chunk_id"]): dict(row) for row in rows}


def search_in_milvus(query_vector: list[float], top_k: int = 3) -> list[dict[str, Any]]:
    connections.connect(
        alias="default",
        host=MILVUS_CONFIG["host"],
        port=MILVUS_CONFIG["port"],
    )

    collection = Collection(MILVUS_CONFIG["collection_name"])
    collection.load()

    search_params = {
        "metric_type": "IP" if NORMALIZE_EMBEDDINGS else "L2",
        "params": {},
    }

    results = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        output_fields=["pg_chunk_id", "doc_id", "chunk_index", "page_no"],
    )

    hits = results[0]
    parsed_hits = []
    for hit in hits:
        entity = hit.entity
        parsed_hits.append(
            {
                "milvus_id": int(hit.id),
                "score": float(hit.distance),
                "pg_chunk_id": int(entity.get("pg_chunk_id")),
                "doc_id": int(entity.get("doc_id")),
                "chunk_index": int(entity.get("chunk_index")),
                "page_no": int(entity.get("page_no")),
            }
        )
    return parsed_hits


def build_context_from_hits(retrieved_hits: list[dict[str, Any]], chunk_map: dict[int, dict[str, Any]]) -> str:
    context_parts = []

    for i, hit in enumerate(retrieved_hits, start=1):
        pg_chunk_id = hit["pg_chunk_id"]
        chunk = chunk_map.get(pg_chunk_id)
        if not chunk:
            continue

        block = f"""[参考资料 {i}]
文件名: {chunk['filename']}
标题: {chunk['title']}
分类: {chunk['category']}
Chunk Index: {chunk['chunk_index']}
页码: {chunk['page_no']}
章节: {chunk['section_title']}
相似度分数: {hit['score']:.6f}
内容:
{chunk['text']}"""
        context_parts.append(block)

    return "\n\n".join(context_parts)


def generate_answer_with_llm(question: str, context: str) -> str:
    system_prompt = """
你是一个基于个人学习资料库进行问答的助手。

请严格遵守以下规则：
1. 只能根据提供的参考资料回答问题。
2. 如果资料不足以完整回答，就明确说明“根据当前检索到的资料，无法完整回答这个问题”。
3. 不要编造资料中没有的信息。
4. 回答要清楚、自然，适合学习场景。
5. 在回答最后用“参考来源：”列出主要参考的文件名和章节。
"""

    user_prompt = f"""
用户问题：
{question}

参考资料：
{context}

请基于以上资料回答。
"""

    response = llm.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    return response.content


# =========================
# LangGraph Nodes
# =========================
def embed_query_node(state: RAGState) -> RAGState:
    question = state["question"]
    query_vector = embedding_service.embed_query(question)
    return {"query_vector": query_vector}


def retrieve_chunks_node(state: RAGState) -> RAGState:
    query_vector = state["query_vector"]
    retrieved_hits = search_in_milvus(query_vector=query_vector, top_k=TOP_K)

    pg_chunk_ids = [item["pg_chunk_id"] for item in retrieved_hits]

    conn = get_pg_connection()
    try:
        chunk_map = fetch_chunks_by_pg_ids(conn, pg_chunk_ids)
    finally:
        conn.close()

    return {
        "retrieved_hits": retrieved_hits,
        "chunk_map": chunk_map,
    }


def build_context_node(state: RAGState) -> RAGState:
    context = build_context_from_hits(
        retrieved_hits=state["retrieved_hits"],
        chunk_map=state["chunk_map"],
    )
    return {"context": context}


def generate_answer_node(state: RAGState) -> RAGState:
    answer = generate_answer_with_llm(
        question=state["question"],
        context=state["context"],
    )
    return {"answer": answer}


# =========================
# Build Graph
# =========================
graph_builder = StateGraph(RAGState)

graph_builder.add_node("embed_query", embed_query_node)
graph_builder.add_node("retrieve_chunks", retrieve_chunks_node)
graph_builder.add_node("build_context", build_context_node)
graph_builder.add_node("generate_answer", generate_answer_node)

graph_builder.add_edge(START, "embed_query")
graph_builder.add_edge("embed_query", "retrieve_chunks")
graph_builder.add_edge("retrieve_chunks", "build_context")
graph_builder.add_edge("build_context", "generate_answer")
graph_builder.add_edge("generate_answer", END)

rag_graph = graph_builder.compile()


# =========================
# Run
# =========================
if __name__ == "__main__":
    question = input("Please enter your question: ").strip()
    result = rag_graph.invoke({"question": question})

    print("\n===== Retrieved Context =====\n")
    print(result.get("context", ""))

    print("\n===== Final Answer =====\n")
    print(result.get("answer", ""))