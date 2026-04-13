import os

os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = r"D:\hf_cache\sentence_transformers"

import psycopg2
from psycopg2.extras import RealDictCursor
from sentence_transformers import SentenceTransformer
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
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
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self.model = SentenceTransformer(model_name, device=device)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        clean_texts = [self._clean_text(t) for t in texts]
        embeddings = self.model.encode(
            clean_texts,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def get_dimension(self) -> int:
        vec = self.embed_texts(["test"])
        return len(vec[0])

    @staticmethod
    def _clean_text(text: str) -> str:
        if not text:
            return ""
        return " ".join(text.strip().split())


def get_pg_connection():
    return psycopg2.connect(
        host=PG_CONFIG["host"],
        port=PG_CONFIG["port"],
        dbname=PG_CONFIG["dbname"],
        user=PG_CONFIG["user"],
        password=PG_CONFIG["password"],
    )


def fetch_pending_chunks(conn, limit: int = 100):
    sql = """
    SELECT
        c.id AS chunk_id,
        c.doc_id,
        c.chunk_index,
        c.text,
        c.page_no,
        c.section_title,
        d.filename,
        d.source_type,
        d.category,
        d.title
    FROM chunks c
    JOIN documents d ON c.doc_id = d.id
    WHERE c.milvus_chunk_id IS NULL
    ORDER BY c.id
    LIMIT %s;
    """
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(sql, (limit,))
        return cur.fetchall()


def update_milvus_chunk_ids(conn, mappings: list[tuple[int, int]]):
    sql = """
    UPDATE chunks
    SET milvus_chunk_id = %s
    WHERE id = %s;
    """
    with conn.cursor() as cur:
        cur.executemany(sql, mappings)


def ensure_milvus_collection(collection_name: str, embedding_dim: int) -> Collection:
    if utility.has_collection(collection_name):
        collection = Collection(collection_name)

        # 保险检查：确认现有 collection 的向量维度
        embedding_field = None
        for field in collection.schema.fields:
            if field.name == "embedding":
                embedding_field = field
                break

        if embedding_field is None:
            raise ValueError(f"Collection {collection_name} has no 'embedding' field.")

        field_dim = embedding_field.params.get("dim")
        if field_dim is not None and int(field_dim) != embedding_dim:
            raise ValueError(
                f"Collection '{collection_name}' dimension mismatch: "
                f"existing={field_dim}, current_model={embedding_dim}"
            )

        print(f"Milvus collection already exists: {collection_name}")
        return collection

    print(f"Creating Milvus collection: {collection_name}")

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="pg_chunk_id", dtype=DataType.INT64),
        FieldSchema(name="doc_id", dtype=DataType.INT64),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
        FieldSchema(name="page_no", dtype=DataType.INT64),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=embedding_dim),
    ]

    schema = CollectionSchema(
        fields=fields,
        description="Document chunk embeddings for study RAG",
    )

    collection = Collection(name=collection_name, schema=schema)

    index_params = {
        "index_type": "FLAT",
        "metric_type": "IP" if NORMALIZE_EMBEDDINGS else "L2",
        "params": {},
    }
    collection.create_index(field_name="embedding", index_params=index_params)

    print(f"Created index on collection: {collection_name}")
    return collection


def insert_into_milvus(collection: Collection, rows: list[dict], embeddings: list[list[float]]) -> list[int]:
    pg_chunk_ids = [int(r["chunk_id"]) for r in rows]
    doc_ids = [int(r["doc_id"]) for r in rows]
    chunk_indexes = [int(r["chunk_index"]) for r in rows]
    page_nos = [int(r["page_no"]) if r["page_no"] is not None else -1 for r in rows]

    data = [
        pg_chunk_ids,
        doc_ids,
        chunk_indexes,
        page_nos,
        embeddings,
    ]

    result = collection.insert(data)
    return result.primary_keys


def main():
    print("Loading embedding model...")
    embedding_service = EmbeddingService(
        model_name=EMBEDDING_MODEL_NAME,
        device=EMBEDDING_DEVICE,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )
    embedding_dim = embedding_service.get_dimension()
    print(f"Embedding model loaded. Dimension = {embedding_dim}")

    print("Connecting to Milvus...")
    connections.connect(
        alias="default",
        host=MILVUS_CONFIG["host"],
        port=MILVUS_CONFIG["port"],
    )

    collection = ensure_milvus_collection(
        collection_name=MILVUS_CONFIG["collection_name"],
        embedding_dim=embedding_dim,
    )

    print("Connecting to PostgreSQL...")
    conn = get_pg_connection()
    conn.autocommit = False

    try:
        rows = fetch_pending_chunks(conn, limit=100)

        if not rows:
            print("No pending chunks found. Nothing to ingest.")
            return

        print(f"Fetched {len(rows)} pending chunks from PostgreSQL.")

        texts = [row["text"] for row in rows]
        print("Generating embeddings...")
        embeddings = embedding_service.embed_texts(texts)

        print("Inserting embeddings into Milvus...")
        milvus_ids = insert_into_milvus(collection, rows, embeddings)

        mappings = []
        for row, milvus_id in zip(rows, milvus_ids):
            mappings.append((int(milvus_id), int(row["chunk_id"])))

        print("Updating PostgreSQL with milvus_chunk_id...")
        update_milvus_chunk_ids(conn, mappings)

        conn.commit()
        collection.load()

        print("Ingestion success.")
        print("Mappings:")
        for row, milvus_id in zip(rows, milvus_ids):
            print(
                f"PG chunk_id={row['chunk_id']} -> Milvus id={milvus_id}, "
                f"doc={row['filename']}, chunk_index={row['chunk_index']}"
            )

    except Exception as e:
        conn.rollback()
        print("Error occurred, rolled back transaction.")
        raise e
    finally:
        conn.close()
        print("PostgreSQL connection closed.")


if __name__ == "__main__":
    main()