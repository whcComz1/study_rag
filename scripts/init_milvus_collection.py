from __future__ import annotations

from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
)

# ===== Milvus 配置 =====
MILVUS_HOST = "192.168.100.128"
MILVUS_PORT = "19530"
COLLECTION_NAME = "embeddings_collection"

# ===== 向量维度 =====
# bge-m3 通常是 1024
EMBEDDING_DIM = 1024

# ===== 是否使用归一化向量 =====
# True 时检索度量建议用 IP
NORMALIZE_EMBEDDINGS = True


def main() -> None:
    print("Connecting to Milvus...")
    connections.connect(
        alias="default",
        host=MILVUS_HOST,
        port=MILVUS_PORT,
    )

    if utility.has_collection(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' already exists.")
        return

    print(f"Creating collection '{COLLECTION_NAME}'...")

    fields = [
        FieldSchema(
            name="id",
            dtype=DataType.INT64,
            is_primary=True,
            auto_id=True,
        ),
        # Milvus 主键

        FieldSchema(
            name="pg_chunk_id",
            dtype=DataType.INT64,
        ),
        # 对应 PostgreSQL chunks.id

        FieldSchema(
            name="doc_id",
            dtype=DataType.INT64,
        ),
        # 对应 PostgreSQL documents.id

        FieldSchema(
            name="chunk_index",
            dtype=DataType.INT64,
        ),
        # 文档内 chunk 顺序

        FieldSchema(
            name="level",
            dtype=DataType.INT64,
        ),
        # chunk 层级：1/2/3

        FieldSchema(
            name="page_no",
            dtype=DataType.INT64,
        ),
        # 页码

        FieldSchema(
            name="is_leaf",
            dtype=DataType.BOOL,
        ),
        # 是否叶子块

        FieldSchema(
            name="filename",
            dtype=DataType.VARCHAR,
            max_length=512,
        ),
        # 文件名

        FieldSchema(
            name="section_title",
            dtype=DataType.VARCHAR,
            max_length=1024,
        ),
        # 所属章节标题

        FieldSchema(
            name="file_path",
            dtype=DataType.VARCHAR,
            max_length=2048,
        ),
        # 文件路径

        FieldSchema(
            name="text_preview",
            dtype=DataType.VARCHAR,
            max_length=2048,
        ),
        # 文本预览

        FieldSchema(
            name="embedding",
            dtype=DataType.FLOAT_VECTOR,
            dim=EMBEDDING_DIM,
        ),
        # 向量字段
    ]

    schema = CollectionSchema(
        fields=fields,
        description="Leaf chunk embeddings for RAG retrieval",
    )

    collection = Collection(
        name=COLLECTION_NAME,
        schema=schema,
    )

    index_params = {
        "index_type": "FLAT",
        "metric_type": "IP" if NORMALIZE_EMBEDDINGS else "L2",
        "params": {},
    }

    print("Creating index...")
    collection.create_index(
        field_name="embedding",
        index_params=index_params,
    )

    print("Loading collection...")
    collection.load()

    print(f"Collection '{COLLECTION_NAME}' created successfully.")


if __name__ == "__main__":
    main()