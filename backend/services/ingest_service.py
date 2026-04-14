"""
数据入库服务
负责：
1. 文档解析
2. 分层 chunk 切分
3. 写入 PostgreSQL
4. 叶子块写入 Milvus
5. 回填父子关系和 Milvus 映射
6. 刷新 BM25 索引
"""

from __future__ import annotations

from backend.chunking.markdown_hierarchical_chunker import MarkdownHierarchicalChunker
from backend.parsers.parser_router import ParserRouter
from backend.services.embedding_service import EmbeddingService
from backend.services.milvus_service import MilvusService
from backend.services.postgres_service import PostgresService
from backend.services.bm25_service import BM25Service


class IngestService:
    """
    入库服务类
    """

    def __init__(self) -> None:
        self.embedding_service = EmbeddingService()
        self.milvus_service = MilvusService()
        self.postgres_service = PostgresService()
        self.parser_router = ParserRouter()
        self.bm25_service = BM25Service()

        self.chunker = MarkdownHierarchicalChunker(
            l2_max_size=1200,
            l3_max_size=400,
            l3_overlap=80,
        )

    def ingest_pending_chunks(self, limit: int = 100) -> int:
        """
        给已经在 PostgreSQL 中、但尚未写入 Milvus 的叶子块补录向量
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

        # 补录完成后刷新 BM25 索引
        self.bm25_service.refresh_index()

        return len(rows)

    def ingest_uploaded_markdown(
        self,
        file_path: str,
        filename: str,
        category: str = "user_upload",
    ) -> tuple[int, int]:
        """
        上传 Markdown 后执行完整入库流程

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
        all_hierarchical_chunks = []
        for page in parsed["pages"]:
            page_no = page["page_no"]
            page_text = page["text"]

            chunks = self.chunker.split(page_text)

            for chunk in chunks:
                chunk.page_no = page_no

            all_hierarchical_chunks.extend(chunks)

        # 4. 先插入 PostgreSQL chunks
        chunks_to_insert = []
        for chunk in all_hierarchical_chunks:
            text_preview = (chunk.text or "")[:1000]
            token_count = self._rough_token_count(chunk.text)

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
                        "block_type": "text",
                    },                       # metadata
                    None,                    # milvus_chunk_id，后面回填
                )
            )

        self.postgres_service.insert_chunks(chunks_to_insert)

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
            # 回表拿 documents 联表字段，供 Milvus metadata 使用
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

        # 8. 刷新 BM25 索引
        self.bm25_service.refresh_index()

        return doc_id, leaf_chunk_count

    @staticmethod
    def _rough_token_count(text: str | None) -> int:
        """
        粗略 token 估算
        """
        if not text:
            return 0
        return max(1, len(text) // 4)