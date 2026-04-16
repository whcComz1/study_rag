from __future__ import annotations

from backend.services.postgres_service import PostgresService
from backend.services.milvus_service import MilvusService
from backend.services.bm25_singleton import bm25_service


class DocumentService:
    def __init__(self) -> None:
        self.postgres_service = PostgresService()
        self.milvus_service = MilvusService()

    def list_documents(self) -> list[dict]:
        return self.postgres_service.list_documents()

    def get_document_detail(self, doc_id: int) -> tuple[dict | None, list[dict]]:
        document = self.postgres_service.get_document_by_id(doc_id)
        if not document:
            return None, []

        chunks = self.postgres_service.fetch_chunks_by_doc_id(doc_id)
        return document, chunks

    def delete_document(self, doc_id: int) -> dict:
        """
        删除文档时同步清理：
        1. Milvus 中的叶子向量
        2. PostgreSQL 中的 document + chunks
        3. BM25 内存索引

        Returns:
            删除统计信息
        """
        document = self.postgres_service.get_document_by_id(doc_id)
        if not document:
            return {
                "success": False,
                "document_id": doc_id,
                "deleted_milvus_vectors": 0,
                "deleted_postgres_chunks": 0,
                "deleted_document": False,
            }

        # 删除前先统计 PostgreSQL chunk 数量
        chunk_count = self.postgres_service.count_chunks_by_doc_id(doc_id)

        # 查该文档的叶子块，用于删除 Milvus 向量
        leaf_chunks = self.postgres_service.fetch_leaf_chunks_by_doc_id(doc_id)
        milvus_ids = [
            int(row["milvus_chunk_id"])
            for row in leaf_chunks
            if row.get("milvus_chunk_id") is not None
        ]

        # 1. 先删 Milvus
        if milvus_ids:
            deleted_milvus_vectors = self.milvus_service.delete_by_milvus_ids(milvus_ids)
        else:
            # 兜底：如果 PG 中没有 milvus_chunk_id，但 Milvus 可能还有 doc_id 残留
            self.milvus_service.delete_by_doc_id(doc_id)
            deleted_milvus_vectors = 0

        # 2. 再删 PostgreSQL 文档
        deleted_document = self.postgres_service.delete_document_by_id(doc_id)

        # 3. 最后刷新 BM25 索引
        if deleted_document:
            print("[BM25] Trigger refresh_index after delete")
            bm25_service.refresh_index()

        return {
            "success": deleted_document,
            "document_id": doc_id,
            "deleted_milvus_vectors": deleted_milvus_vectors,
            "deleted_postgres_chunks": chunk_count if deleted_document else 0,
            "deleted_document": deleted_document,
        }