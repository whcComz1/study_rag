from __future__ import annotations

from backend.services.postgres_service import PostgresService
from backend.services.milvus_service import MilvusService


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

    def delete_document(self, doc_id: int) -> bool:
        """
        先删 Milvus 里的叶子向量，再删 PostgreSQL 里的文档。
        """
        document = self.postgres_service.get_document_by_id(doc_id)
        if not document:
            return False

        leaf_chunks = self.postgres_service.fetch_leaf_chunks_by_doc_id(doc_id)
        milvus_ids = [
            int(row["milvus_chunk_id"])
            for row in leaf_chunks
            if row.get("milvus_chunk_id") is not None
        ]

        # 优先按具体 milvus 主键删除
        if milvus_ids:
            self.milvus_service.delete_by_milvus_ids(milvus_ids)
        else:
            # 兜底：如果 PG 里没记录 milvus_chunk_id，但 Milvus 里可能有 doc_id 残留
            self.milvus_service.delete_by_doc_id(doc_id)

        # 最后删 PostgreSQL 文档，依赖 ON DELETE CASCADE 删除 chunks
        return self.postgres_service.delete_document_by_id(doc_id)