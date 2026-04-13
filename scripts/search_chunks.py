from __future__ import annotations

import os
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer
from pymilvus import connections, Collection

# =========================
# Cache config
# =========================
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = r"D:\hf_cache\sentence_transformers"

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


def main():
    query = input("Please enter your question: ").strip()
    if not query:
        print("Empty query. Exit.")
        return

    print("Loading embedding model...")
    embedding_service = EmbeddingService(
        model_name=EMBEDDING_MODEL_NAME,
        device=EMBEDDING_DEVICE,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )

    print("Embedding query...")
    query_vector = embedding_service.embed_query(query)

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

    print("\n===== Search Results =====\n")
    for i, item in enumerate(milvus_results, start=1):
        pg_chunk_id = item["pg_chunk_id"]
        chunk = chunk_map.get(pg_chunk_id)

        print(f"[Top {i}]")
        print(f"Score: {item['distance']:.6f}")
        print(f"Milvus ID: {item['milvus_id']}")
        print(f"PG Chunk ID: {pg_chunk_id}")

        if chunk:
            print(f"File: {chunk['filename']}")
            print(f"Title: {chunk['title']}")
            print(f"Category: {chunk['category']}")
            print(f"Chunk Index: {chunk['chunk_index']}")
            print(f"Page No: {chunk['page_no']}")
            print(f"Section: {chunk['section_title']}")
            print("Text:")
            print(chunk["text"])
        else:
            print("Chunk text not found in PostgreSQL.")

        print("-" * 60)


if __name__ == "__main__":
    main()