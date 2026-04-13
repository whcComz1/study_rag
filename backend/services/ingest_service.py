"""
数据入库服务
负责：
1. 文档解析
2. 分层 chunk 切分
3. 写入 PostgreSQL
4. 叶子块写入 Milvus
5. 回填父子关系和 Milvus 映射
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.chunking.markdown_hierarchical_chunker import MarkdownHierarchicalChunker
from backend.parsers.parser_router import ParserRouter
from backend.services.embedding_service import EmbeddingService
from backend.services.milvus_service import MilvusService
from backend.services.postgres_service import PostgresService


class IngestService:
    """
    入库服务类
    """

    def __init__(self) -> None:
        self.embedding_service = EmbeddingService()
        self.milvus_service = MilvusService()
        self.postgres_service = PostgresService()
        self.parser_router = ParserRouter()

        # SuperMew Lite 风格的 Markdown 分层切块器
        self.chunker = MarkdownHierarchicalChunker(
            l2_max_size=1200,
            l3_max_size=400,
            l3_overlap=80,
        )

    def ingest_pending_chunks(self, limit: int = 100) -> int:
        """
        给已经在 PostgreSQL 中、但尚未写入 Milvus 的叶子块补录向量

        Returns:
            实际写入 Milvus 的叶子块数量
        """
        rows = self.postgres_service.fetch_pending_chunks(limit=limit)
        if not rows:
            return 0

        embedding_dim = self.embedding_service.get_dimension()
        self.milvus_service.ensure_collection(embedding_dim=embedding_dim)

        embeddings = self.embedding_service.embed_texts([row["text"] for row in rows])
        milvus_ids = self.milvus_service.insert_embeddings(rows, embeddings)

        mappings = []
        for row, milvus_id in zip(rows, milvus_ids):
            mappings.append((int(milvus_id), int(row["chunk_id"])))

        self.postgres_service.update_milvus_chunk_ids(mappings)
        return len(rows)

    def ingest_uploaded_markdown(
        self,
        file_path: str,
        filename: str,
        category: str = "user_upload",
    ) -> tuple[int, int]:
        """
        上传 Markdown 后执行完整入库流程

        流程：
        1. 解析 Markdown
        2. 分层 chunk（L1/L2/L3）
        3. 插入 documents
        4. 插入 chunks（先不回填 parent_chunk_id / milvus_chunk_id）
        5. 回填 parent_chunk_id
        6. 只取 leaf chunks 写入 Milvus
        7. 回填 milvus_chunk_id
        8. 更新 documents 的 chunk_count / leaf_chunk_count

        Returns:
            (doc_id, leaf_chunk_count)
        """
        # 1. 解析文件
        parsed = self.parser_router.parse(file_path)

        # 2. 插入 documents
        doc_id = self.postgres_service.insert_document(
            filename=filename,
            title=parsed.get("title"),
            source_type=parsed.get("source_type", "md"),
            category=category,
            file_path=file_path,
            parser_name="markdown_hierarchical_chunker",
            status="ready",
            metadata={
                "original_filename": filename,
                "parser": "markdown",
            },
        )

        # 3. 分层切块
        # 当前 Markdown parser 一般只有一页
        all_hierarchical_chunks = []
        for page in parsed["pages"]:
            page_no = page["page_no"]
            page_text = page["text"]

            chunks = self.chunker.split(page_text)

            # 强制覆盖 page_no，保证字段一致
            for chunk in chunks:
                chunk.page_no = page_no

            all_hierarchical_chunks.extend(chunks)

        # 4. 先插入 PostgreSQL chunks
        chunks_to_insert = []
        for chunk in all_hierarchical_chunks:
            text_preview = (chunk.text or "")[:1000]
            token_count = self._rough_token_count(chunk.text)

            # 注意这里字段顺序必须和 PostgresService.insert_chunks() 一致
            chunks_to_insert.append(
                (
                    doc_id,                  # doc_id
                    chunk.chunk_index,       # chunk_index
                    chunk.level,             # level
                    None,                    # parent_chunk_id，后面回填
                    chunk.is_leaf,           # is_leaf
                    chunk.section_title,     # section_title
                    chunk.page_no,           # page_no
                    None,                    # start_offset
                    None,                    # end_offset
                    chunk.text,              # text
                    text_preview,            # text_preview
                    token_count,             # token_count
                    {
                        "source_type": "md",
                    },                       # metadata
                    None,                    # milvus_chunk_id，后面回填
                )
            )

        inserted_ids = self.postgres_service.insert_chunks(chunks_to_insert)

        # 5. 回填 parent_chunk_id
        inserted_rows = self.postgres_service.fetch_chunks_by_doc_id(doc_id)
        index_to_pg_id = {
            row["chunk_index"]: row["chunk_id"]
            for row in inserted_rows
        }

        parent_mappings = []
        for chunk in all_hierarchical_chunks:
            if chunk.parent_chunk_index is not None:
                child_pg_id = index_to_pg_id[chunk.chunk_index]
                parent_pg_id = index_to_pg_id[chunk.parent_chunk_index]
                parent_mappings.append((parent_pg_id, child_pg_id))

        if parent_mappings:
            self.postgres_service.update_parent_chunk_ids(parent_mappings)

        # 6. 取 leaf chunks，准备写入 Milvus
        leaf_rows = self.postgres_service.fetch_leaf_chunks_by_doc_id(doc_id)

        if leaf_rows:
            # 为了让 Milvus 拿到 filename / file_path / title 等字段，
            # 重新用 fetch_chunks_by_ids 回表一次，拿到 documents 联表信息
            leaf_chunk_ids = [row["chunk_id"] for row in leaf_rows]
            leaf_row_map = self.postgres_service.fetch_chunks_by_ids(leaf_chunk_ids)
            leaf_rows_for_milvus = list(leaf_row_map.values())

            embedding_dim = self.embedding_service.get_dimension()
            self.milvus_service.ensure_collection(embedding_dim=embedding_dim)

            embeddings = self.embedding_service.embed_texts(
                [row["text"] for row in leaf_rows_for_milvus]
            )

            milvus_ids = self.milvus_service.insert_embeddings(
                leaf_rows_for_milvus,
                embeddings,
            )

            milvus_mappings = []
            for row, milvus_id in zip(leaf_rows_for_milvus, milvus_ids):
                milvus_mappings.append((int(milvus_id), int(row["chunk_id"])))

            self.postgres_service.update_milvus_chunk_ids(milvus_mappings)

        # 7. 更新 documents 统计字段
        total_chunk_count = self.postgres_service.count_chunks_by_doc_id(doc_id)
        leaf_chunk_count = self.postgres_service.count_leaf_chunks_by_doc_id(doc_id)

        self.postgres_service.update_document_counts(
            doc_id=doc_id,
            chunk_count=total_chunk_count,
            leaf_chunk_count=leaf_chunk_count,
        )

        return doc_id, leaf_chunk_count

    @staticmethod
    def _rough_token_count(text: str | None) -> int:
        """
        粗略 token 估算
        这里只做一个轻量统计，后面需要更精确时可替换成 tokenizer
        """
        if not text:
            return 0
        return max(1, len(text) // 4)