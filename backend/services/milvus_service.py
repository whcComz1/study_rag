"""
Milvus 向量数据库服务
负责向量存储、索引、相似度检索和删除
"""

from __future__ import annotations

from typing import Any

from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
)

from backend.config import (
    MILVUS_HOST,
    MILVUS_PORT,
    MILVUS_COLLECTION_NAME,
    NORMALIZE_EMBEDDINGS,
)


class MilvusService:
    """
    Milvus 向量数据库服务类

    设计思路：
    1. Milvus 只存叶子块（L3）的向量
    2. PostgreSQL 存完整 chunk 正文、父子关系、业务元数据
    3. Milvus 中额外保留少量轻量 metadata，方便：
       - 检索结果展示
       - 按文档删除
       - 调试与过滤
    """

    def connect(self) -> None:
        """连接到 Milvus 服务器"""
        connections.connect(
            alias="default",
            host=MILVUS_HOST,
            port=MILVUS_PORT,
        )

    def ensure_collection(self, embedding_dim: int) -> Collection:
        """
        确保向量集合存在，不存在则创建。

        新版字段设计更接近成熟 RAG 系统：
        - 主体仍是向量
        - 加入少量 metadata 字段
        - 不把 PostgreSQL 的完整正文和复杂关系全部搬过来

        Args:
            embedding_dim: 向量维度，例如 bge-m3 通常是 1024

        Returns:
            Milvus Collection 对象
        """
        self.connect()

        # 如果集合已存在，先返回
        if utility.has_collection(MILVUS_COLLECTION_NAME):
            collection = Collection(MILVUS_COLLECTION_NAME)

            # 简单检查 embedding 维度是否匹配
            embedding_field = None
            for field in collection.schema.fields:
                if field.name == "embedding":
                    embedding_field = field
                    break

            if embedding_field is None:
                raise ValueError(
                    f"Collection '{MILVUS_COLLECTION_NAME}' exists but has no 'embedding' field."
                )

            field_dim = embedding_field.params.get("dim")
            if field_dim is not None and int(field_dim) != embedding_dim:
                raise ValueError(
                    f"Collection '{MILVUS_COLLECTION_NAME}' dimension mismatch: "
                    f"existing={field_dim}, current_model={embedding_dim}"
                )

            return collection

        # -------------------------
        # 定义集合字段结构
        # -------------------------
        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.INT64,
                is_primary=True,
                auto_id=True,
            ),
            # Milvus 主键，由 Milvus 自动生成

            FieldSchema(
                name="pg_chunk_id",
                dtype=DataType.INT64,
            ),
            # 对应 PostgreSQL chunks.id
            # 检索后回表用

            FieldSchema(
                name="doc_id",
                dtype=DataType.INT64,
            ),
            # 对应 PostgreSQL documents.id
            # 删除整篇文档时很有用

            FieldSchema(
                name="chunk_index",
                dtype=DataType.INT64,
            ),
            # 文档内 chunk 顺序编号

            FieldSchema(
                name="level",
                dtype=DataType.INT64,
            ),
            # chunk 层级
            # 当前设计里通常插入的是 L3 叶子块，但保留这个字段更稳

            FieldSchema(
                name="page_no",
                dtype=DataType.INT64,
            ),
            # 页码
            # Markdown 通常固定为 1；PDF / PPTX 后续会有用

            FieldSchema(
                name="is_leaf",
                dtype=DataType.BOOL,
            ),
            # 是否叶子块
            # 当前 Milvus 中理论上都应为 True，但保留字段方便调试

            FieldSchema(
                name="filename",
                dtype=DataType.VARCHAR,
                max_length=512,
            ),
            # 文件名，例如 Docker.md

            FieldSchema(
                name="section_title",
                dtype=DataType.VARCHAR,
                max_length=1024,
            ),
            # 所属章节标题，例如“数据卷”

            FieldSchema(
                name="file_path",
                dtype=DataType.VARCHAR,
                max_length=2048,
            ),
            # 文件原始路径，方便调试和追踪来源

            FieldSchema(
                name="text_preview",
                dtype=DataType.VARCHAR,
                max_length=2048,
            ),
            # 文本预览
            # 这里只放截断后的预览，不建议把完整正文都放 Milvus

            FieldSchema(
                name="embedding",
                dtype=DataType.FLOAT_VECTOR,
                dim=embedding_dim,
            ),
            # 向量字段
        ]

        schema = CollectionSchema(
            fields=fields,
            description="Leaf chunk embeddings for RAG retrieval",
        )

        collection = Collection(
            name=MILVUS_COLLECTION_NAME,
            schema=schema,
        )

        # 创建向量索引
        index_params = {
            "index_type": "FLAT",
            "metric_type": "IP" if NORMALIZE_EMBEDDINGS else "L2",
            "params": {},
        }

        collection.create_index(
            field_name="embedding",
            index_params=index_params,
        )

        return collection

    def insert_embeddings(self, rows: list[dict[str, Any]], embeddings: list[list[float]]) -> list[int]:
        """
        批量插入向量数据到 Milvus

        Args:
            rows: PostgreSQL 中的 chunk 数据列表
                  每个 row 至少要包含：
                  - chunk_id
                  - doc_id
                  - chunk_index
                  - level
                  - page_no
                  - is_leaf
                  - filename
                  - section_title
                  - file_path
                  - text 或 text_preview
            embeddings: 对应的向量列表

        Returns:
            插入后的 Milvus 主键 id 列表
        """
        collection = Collection(MILVUS_COLLECTION_NAME)

        pg_chunk_ids = [int(r["chunk_id"]) for r in rows]
        doc_ids = [int(r["doc_id"]) for r in rows]
        chunk_indexes = [int(r["chunk_index"]) for r in rows]
        levels = [int(r["level"]) if r.get("level") is not None else 3 for r in rows]
        page_nos = [int(r["page_no"]) if r.get("page_no") is not None else -1 for r in rows]
        is_leaf_list = [bool(r["is_leaf"]) if r.get("is_leaf") is not None else True for r in rows]

        filenames = [str(r.get("filename") or "")[:512] for r in rows]
        section_titles = [str(r.get("section_title") or "")[:1024] for r in rows]
        file_paths = [str(r.get("file_path") or "")[:2048] for r in rows]

        # 优先使用 text_preview；如果没有，就从 text 截断
        text_previews = []
        for r in rows:
            preview = r.get("text_preview")
            if not preview:
                preview = str(r.get("text") or "")[:2048]
            text_previews.append(str(preview)[:2048])

        # 数据顺序必须和 schema 字段顺序一致（去掉 auto_id 主键）
        data = [
            pg_chunk_ids,
            doc_ids,
            chunk_indexes,
            levels,
            page_nos,
            is_leaf_list,
            filenames,
            section_titles,
            file_paths,
            text_previews,
            embeddings,
        ]

        result = collection.insert(data)
        return result.primary_keys

    def search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        """
        在 Milvus 中检索最相似的向量

        Args:
            query_vector: 查询向量
            top_k: 返回最相似的 K 个结果

        Returns:
            检索结果列表
        """
        self.connect()
        collection = Collection(MILVUS_COLLECTION_NAME)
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
            output_fields=[
                "pg_chunk_id",
                "doc_id",
                "chunk_index",
                "level",
                "page_no",
                "is_leaf",
                "filename",
                "section_title",
                "file_path",
                "text_preview",
            ],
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
                    "level": int(entity.get("level")),
                    "page_no": int(entity.get("page_no")),
                    "is_leaf": bool(entity.get("is_leaf")),
                    "filename": entity.get("filename"),
                    "section_title": entity.get("section_title"),
                    "file_path": entity.get("file_path"),
                    "text_preview": entity.get("text_preview"),
                }
            )

        return parsed_hits

    def delete_by_milvus_ids(self, milvus_ids: list[int]) -> int:
        """
        根据 Milvus 主键 id 删除向量。

        Args:
            milvus_ids: Milvus 主键 id 列表

        Returns:
            请求删除的向量数量
        """
        if not milvus_ids:
            return 0

        self.connect()
        collection = Collection(MILVUS_COLLECTION_NAME)

        expr = f"id in [{','.join(str(x) for x in milvus_ids)}]"
        collection.delete(expr)

        return len(milvus_ids)

    def delete_by_doc_id(self, doc_id: int) -> None:
        """
        兜底删除：按 doc_id 删除某篇文档的所有向量。

        Args:
            doc_id: PostgreSQL documents.id
        """
        self.connect()
        collection = Collection(MILVUS_COLLECTION_NAME)

        expr = f"doc_id == {doc_id}"
        collection.delete(expr)