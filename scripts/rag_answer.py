from __future__ import annotations

import os
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# =========================
# Cache config
# =========================
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = r"D:\hf_cache\sentence_transformers"

# =========================
# Env / LLM config
# =========================
_ = load_dotenv()

model = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="qwen3-coder-plus",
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


class EmbeddingService:
    def __init__(self, model_name: str, device: str = "cpu", normalize_embeddings: bool = True):
        self.model = SentenceTransformer(model_name, device=device)
        self.normalize_embeddings = normalize_embeddings

    def embed_query(self, query: str) -> list[float]:
        query = " ".join(query.strip().split())
        vec = self.model.encode(
            query,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vec.tolist()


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


def search_in_milvus(query_vector: list[float], top_k: int = 3):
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
    return results


def build_context(milvus_results: list[dict], chunk_map: dict[int, dict[str, Any]]) -> str:
    context_parts = []

    for i, item in enumerate(milvus_results, start=1):
        pg_chunk_id = item["pg_chunk_id"]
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
内容:
{chunk['text']}
"""
        context_parts.append(block)

    return "\n\n".join(context_parts)


def ask_llm(question: str, context: str) -> str:
    system_prompt = """
你是一个基于个人学习资料库进行问答的助手。

请严格遵守以下规则：
1. 只能根据提供的“参考资料”回答问题。
2. 如果资料不足以回答，就明确说“根据当前检索到的资料，无法完整回答这个问题”。
3. 不要编造资料中没有的信息。
4. 回答尽量清楚、自然、适合学习场景。
5. 在回答最后，用“参考来源：”列出你主要参考的文件名或章节。
"""

    user_prompt = f"""
用户问题：
{question}

参考资料：
{context}

请基于以上资料回答。
"""

    response = model.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    return response.content


def main():
    question = input("Please enter your question: ").strip()
    if not question:
        print("Empty question. Exit.")
        return

    print("Loading embedding model...")
    embedding_service = EmbeddingService(
        model_name=EMBEDDING_MODEL_NAME,
        device=EMBEDDING_DEVICE,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )

    print("Embedding query...")
    query_vector = embedding_service.embed_query(question)

    print("Searching in Milvus...")
    results = search_in_milvus(query_vector=query_vector, top_k=3)

    hits = results[0]
    if not hits:
        print("No results found.")
        return

    pg_chunk_ids = []
    milvus_results = []

    for hit in hits:
        entity = hit.entity
        pg_chunk_id = int(entity.get("pg_chunk_id"))
        milvus_results.append({
            "milvus_id": int(hit.id),
            "distance": float(hit.distance),
            "pg_chunk_id": pg_chunk_id,
            "doc_id": int(entity.get("doc_id")),
            "chunk_index": int(entity.get("chunk_index")),
            "page_no": int(entity.get("page_no")),
        })
        pg_chunk_ids.append(pg_chunk_id)

    print("Fetching chunk texts from PostgreSQL...")
    conn = get_pg_connection()
    try:
        chunk_map = fetch_chunks_by_pg_ids(conn, pg_chunk_ids)
    finally:
        conn.close()

    context = build_context(milvus_results, chunk_map)

    print("\n===== Retrieved Context =====\n")
    print(context)

    print("\n===== LLM Answer =====\n")
    answer = ask_llm(question, context)
    print(answer)


if __name__ == "__main__":
    main()