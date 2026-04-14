"""
PostgreSQL 数据库服务
负责 documents / chunks / chat_sessions / chat_messages 的增删改查
"""

from __future__ import annotations

from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor, Json

from backend.config import PG_HOST, PG_PORT, PG_DBNAME, PG_USER, PG_PASSWORD


class PostgresService:
    """
    PostgreSQL 服务类

    设计目标：
    1. documents：文档主表
    2. chunks：分层 chunk 表（L1/L2/L3 + 父子关系）
    3. chat_sessions：会话表
    4. chat_messages：消息表
    """

    # =========================================
    # 基础连接
    # =========================================
    def get_connection(self):
        """获取 PostgreSQL 连接"""
        return psycopg2.connect(
            host=PG_HOST,
            port=PG_PORT,
            dbname=PG_DBNAME,
            user=PG_USER,
            password=PG_PASSWORD,
        )

    # =========================================
    # documents 表
    # =========================================
    def insert_document(
        self,
        filename: str,
        source_type: str,
        category: str | None,
        title: str | None,
        file_path: str,
        file_hash: str | None = None,
        parser_name: str | None = None,
        status: str = "ready",
        chunk_count: int = 0,
        leaf_chunk_count: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """
        插入一条文档记录

        Returns:
            新插入文档的 id
        """
        sql = """
        INSERT INTO documents (
            filename,
            title,
            source_type,
            category,
            file_path,
            file_hash,
            parser_name,
            status,
            chunk_count,
            leaf_chunk_count,
            metadata
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        filename,
                        title,
                        source_type,
                        category,
                        file_path,
                        file_hash,
                        parser_name,
                        status,
                        chunk_count,
                        leaf_chunk_count,
                        Json(metadata or {}),
                    ),
                )
                doc_id = cur.fetchone()[0]
            conn.commit()
            return int(doc_id)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_documents(self) -> list[dict[str, Any]]:
        """获取文档列表"""
        sql = """
        SELECT
            id,
            filename,
            title,
            source_type,
            category,
            file_path,
            file_hash,
            parser_name,
            status,
            chunk_count,
            leaf_chunk_count,
            metadata,
            created_at,
            updated_at
        FROM documents
        ORDER BY id DESC;
        """
        conn = self.get_connection()
        try:
            # 让数据库查询结果，直接变成【字段名：值】的字典
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql)
                rows = cur.fetchall()
                return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_document_by_id(self, doc_id: int) -> dict[str, Any] | None:
        """按 id 查询单个文档"""
        sql = """
        SELECT
            id,
            filename,
            title,
            source_type,
            category,
            file_path,
            file_hash,
            parser_name,
            status,
            chunk_count,
            leaf_chunk_count,
            metadata,
            created_at,
            updated_at
        FROM documents
        WHERE id = %s;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (doc_id,))
                row = cur.fetchone()
                return dict(row) if row else None
        finally:
            conn.close()

    def get_document_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        """按文件 hash 查询文档，用于防重复上传"""
        sql = """
        SELECT
            id,
            filename,
            title,
            source_type,
            category,
            file_path,
            file_hash,
            parser_name,
            status,
            chunk_count,
            leaf_chunk_count,
            metadata,
            created_at,
            updated_at
        FROM documents
        WHERE file_hash = %s
        LIMIT 1;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (file_hash,))
                row = cur.fetchone()
                return dict(row) if row else None
        finally:
            conn.close()

    def update_document_status(self, doc_id: int, status: str) -> bool:
        """更新文档状态"""
        sql = """
        UPDATE documents
        SET status = %s,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = %s;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (status, doc_id))
                updated = cur.rowcount > 0
            conn.commit()
            return updated
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def update_document_counts(
        self,
        doc_id: int,
        chunk_count: int,
        leaf_chunk_count: int,
    ) -> bool:
        """更新文档 chunk 数量统计"""
        sql = """
        UPDATE documents
        SET chunk_count = %s,
            leaf_chunk_count = %s,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = %s;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (chunk_count, leaf_chunk_count, doc_id))
                updated = cur.rowcount > 0
            conn.commit()
            return updated
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def update_document_metadata(self, doc_id: int, metadata: dict[str, Any]) -> bool:
        """更新文档 metadata"""
        sql = """
        UPDATE documents
        SET metadata = %s,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = %s;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (Json(metadata), doc_id))
                updated = cur.rowcount > 0
            conn.commit()
            return updated
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def delete_document_by_id(self, doc_id: int) -> bool:
        """
        删除文档主记录
        依赖 chunks 表外键 ON DELETE CASCADE 自动删除 chunks
        """
        sql = """
        DELETE FROM documents
        WHERE id = %s;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id,))
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # =========================================
    # chunks 表
    # =========================================
    def insert_chunks(self, chunks_data: list[tuple]) -> list[int]:
        """
        批量插入 chunks

        每个 item 格式：
        (
            doc_id,
            chunk_index,
            level,
            parent_chunk_id,
            is_leaf,
            section_title,
            page_no,
            start_offset,
            end_offset,
            text,
            text_preview,
            token_count,
            metadata,
            milvus_chunk_id
        )
        """
        sql = """
        INSERT INTO chunks (
            doc_id,
            chunk_index,
            level,
            parent_chunk_id,
            is_leaf,
            section_title,
            page_no,
            start_offset,
            end_offset,
            text,
            text_preview,
            token_count,
            metadata,
            milvus_chunk_id
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
        """
        conn = self.get_connection()
        conn.autocommit = False
        inserted_ids: list[int] = []
        try:
            with conn.cursor() as cur:
                for item in chunks_data:
                    normalized = list(item)
                    # metadata 转 JSONB
                    if len(normalized) >= 13:
                        metadata = normalized[12]
                        normalized[12] = Json(metadata or {})
                    cur.execute(sql, tuple(normalized))
                    inserted_ids.append(int(cur.fetchone()[0]))
            conn.commit()
            return inserted_ids
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def fetch_chunks_by_doc_id(self, doc_id: int) -> list[dict[str, Any]]:
        """查询某篇文档的全部 chunks"""
        sql = """
        SELECT
            id AS chunk_id,
            doc_id,
            chunk_index,
            level,
            parent_chunk_id,
            is_leaf,
            section_title,
            page_no,
            start_offset,
            end_offset,
            text,
            text_preview,
            token_count,
            metadata,
            milvus_chunk_id,
            created_at
        FROM chunks
        WHERE doc_id = %s
        ORDER BY chunk_index;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (doc_id,))
                rows = cur.fetchall()
                return [dict(row) for row in rows]
        finally:
            conn.close()

    def fetch_chunk_by_id(self, chunk_id: int) -> dict[str, Any] | None:
        """按 chunk_id 查询单个 chunk"""
        sql = """
        SELECT
            id AS chunk_id,
            doc_id,
            chunk_index,
            level,
            parent_chunk_id,
            is_leaf,
            section_title,
            page_no,
            start_offset,
            end_offset,
            text,
            text_preview,
            token_count,
            metadata,
            milvus_chunk_id,
            created_at
        FROM chunks
        WHERE id = %s;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (chunk_id,))
                row = cur.fetchone()
                return dict(row) if row else None
        finally:
            conn.close()

    def fetch_leaf_chunks_by_doc_id(self, doc_id: int) -> list[dict[str, Any]]:
        """查询某篇文档的所有叶子块"""
        sql = """
        SELECT
            id AS chunk_id,
            doc_id,
            chunk_index,
            level,
            parent_chunk_id,
            is_leaf,
            section_title,
            page_no,
            text,
            text_preview,
            milvus_chunk_id
        FROM chunks
        WHERE doc_id = %s
          AND is_leaf = TRUE
        ORDER BY chunk_index;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (doc_id,))
                rows = cur.fetchall()
                return [dict(row) for row in rows]
        finally:
            conn.close()

    def count_chunks_by_doc_id(self, doc_id: int) -> int:
        """统计某篇文档总 chunk 数"""
        sql = """
        SELECT COUNT(*) AS cnt
        FROM chunks
        WHERE doc_id = %s;
        """
        conn = self.get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id,))
                row = cur.fetchone()
                return int(row[0]) if row else 0
        finally:
            conn.close()

    def count_leaf_chunks_by_doc_id(self, doc_id: int) -> int:
        """统计某篇文档叶子 chunk 数"""
        sql = """
        SELECT COUNT(*) AS cnt
        FROM chunks
        WHERE doc_id = %s
          AND is_leaf = TRUE;
        """
        conn = self.get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (doc_id,))
                row = cur.fetchone()
                return int(row[0]) if row else 0
        finally:
            conn.close()

    def update_parent_chunk_ids(self, mappings: list[tuple[int, int]]) -> None:
        """
        回填父块关系

        mapping 格式：
        (parent_chunk_id, chunk_id)
        """
        sql = """
        UPDATE chunks
        SET parent_chunk_id = %s
        WHERE id = %s;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.executemany(sql, mappings)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def update_milvus_chunk_ids(self, mappings: list[tuple[int, int]]) -> None:
        """
        回填 Milvus 主键映射

        mapping 格式：
        (milvus_chunk_id, chunk_id)
        """
        sql = """
        UPDATE chunks
        SET milvus_chunk_id = %s
        WHERE id = %s;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.executemany(sql, mappings)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def fetch_chunks_by_ids(self, pg_chunk_ids: list[int]) -> dict[int, dict[str, Any]]:
        """
        按 PostgreSQL chunk_id 列表取 chunk
        返回 dict: {chunk_id: row}
        """
        if not pg_chunk_ids:
            return {}

        sql = """
        SELECT
            c.id AS chunk_id,
            c.doc_id,
            c.chunk_index,
            c.level,
            c.parent_chunk_id,
            c.is_leaf,
            c.section_title,
            c.page_no,
            c.start_offset,
            c.end_offset,
            c.text,
            c.text_preview,
            c.token_count,
            c.metadata,
            c.milvus_chunk_id,

            d.filename,
            d.title,
            d.source_type,
            d.category,
            d.file_path
        FROM chunks c
        JOIN documents d ON c.doc_id = d.id
        WHERE c.id = ANY(%s);
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (pg_chunk_ids,))
                rows = cur.fetchall()
                return {int(row["chunk_id"]): dict(row) for row in rows}
        finally:
            conn.close()

    def fetch_chunks_with_parents_by_ids(self, pg_chunk_ids: list[int]) -> list[dict[str, Any]]:
        """
        按叶子 chunk id 查询其父块 / 祖父块信息
        用于 parent-aware retrieval
        """
        if not pg_chunk_ids:
            return []

        sql = """
        SELECT
            c.id AS chunk_id,
            c.doc_id,
            c.chunk_index,
            c.text,
            c.text_preview,
            c.page_no,
            c.section_title,
            c.milvus_chunk_id,
            c.level,
            c.parent_chunk_id,
            c.is_leaf,

            p.id AS parent_id,
            p.chunk_index AS parent_chunk_index,
            p.text AS parent_text,
            p.section_title AS parent_section_title,
            p.level AS parent_level,
            p.parent_chunk_id AS grandparent_chunk_id,

            gp.id AS grandparent_id,
            gp.chunk_index AS grandparent_chunk_index,
            gp.text AS grandparent_text,
            gp.section_title AS grandparent_section_title,
            gp.level AS grandparent_level,

            d.filename,
            d.source_type,
            d.category,
            d.title,
            d.file_path
        FROM chunks c
        JOIN documents d ON c.doc_id = d.id
        LEFT JOIN chunks p ON c.parent_chunk_id = p.id
        LEFT JOIN chunks gp ON p.parent_chunk_id = gp.id
        WHERE c.id = ANY(%s)
        ORDER BY c.id;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (pg_chunk_ids,))
                rows = cur.fetchall()
                return [dict(row) for row in rows]
        finally:
            conn.close()

    def fetch_pending_chunks(self, limit: int = 100) -> list[dict[str, Any]]:
        """
        查询还没写入 Milvus 的叶子块
        主要用于补录索引
        """
        sql = """
        SELECT
            c.id AS chunk_id,
            c.doc_id,
            c.chunk_index,
            c.level,
            c.parent_chunk_id,
            c.is_leaf,
            c.section_title,
            c.page_no,
            c.text,
            c.text_preview,
            c.token_count,
            c.metadata,
            c.milvus_chunk_id,

            d.filename,
            d.source_type,
            d.category,
            d.title,
            d.file_path
        FROM chunks c
        JOIN documents d ON c.doc_id = d.id
        WHERE c.is_leaf = TRUE
          AND c.milvus_chunk_id IS NULL
        ORDER BY c.id
        LIMIT %s;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (limit,))
                rows = cur.fetchall()
                return [dict(row) for row in rows]
        finally:
            conn.close()

    # =========================================
    # chat_sessions 表
    # =========================================
    def create_chat_session(
        self,
        title: str | None = None,
        user_id: int | None = None,
        summary: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """创建会话"""
        sql = """
        INSERT INTO chat_sessions (title, user_id, summary, metadata)
        VALUES (%s, %s, %s, %s)
        RETURNING id;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        title,
                        user_id,
                        summary,
                        Json(metadata or {}),
                    ),
                )
                session_id = cur.fetchone()[0]
            conn.commit()
            return int(session_id)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_chat_sessions(self) -> list[dict[str, Any]]:
        """获取会话列表"""
        sql = """
        SELECT
            id,
            title,
            user_id,
            summary,
            metadata,
            created_at,
            updated_at
        FROM chat_sessions
        ORDER BY id DESC;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql)
                rows = cur.fetchall()
                return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_chat_session_by_id(self, session_id: int) -> dict[str, Any] | None:
        """按 id 获取会话"""
        sql = """
        SELECT
            id,
            title,
            user_id,
            summary,
            metadata,
            created_at,
            updated_at
        FROM chat_sessions
        WHERE id = %s;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (session_id,))
                row = cur.fetchone()
                return dict(row) if row else None
        finally:
            conn.close()

    def update_chat_session(
        self,
        session_id: int,
        title: str | None = None,
        summary: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """更新会话"""
        sql = """
        UPDATE chat_sessions
        SET title = COALESCE(%s, title),
            summary = COALESCE(%s, summary),
            metadata = COALESCE(%s, metadata),
            updated_at = CURRENT_TIMESTAMP
        WHERE id = %s;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        title,
                        summary,
                        Json(metadata) if metadata is not None else None,
                        session_id,
                    ),
                )
                updated = cur.rowcount > 0
            conn.commit()
            return updated
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def delete_chat_session(self, session_id: int) -> bool:
        """删除会话"""
        sql = """
        DELETE FROM chat_sessions
        WHERE id = %s;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(sql, (session_id,))
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # =========================================
    # chat_messages 表
    # =========================================
    def insert_chat_message(
        self,
        session_id: int,
        role: str,
        content: str,
        question: str | None = None,
        answer: str | None = None,
        retrieved_context: str | None = None,
        retrieved_chunk_ids: list[int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """插入一条聊天消息"""
        sql = """
        INSERT INTO chat_messages (
            session_id,
            role,
            content,
            question,
            answer,
            retrieved_context,
            retrieved_chunk_ids,
            metadata
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
        """
        conn = self.get_connection()
        conn.autocommit = False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (
                        session_id,
                        role,
                        content,
                        question,
                        answer,
                        retrieved_context,
                        Json(retrieved_chunk_ids or []),
                        Json(metadata or {}),
                    ),
                )
                message_id = cur.fetchone()[0]
            conn.commit()
            return int(message_id)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_messages_by_session_id(self, session_id: int) -> list[dict[str, Any]]:
        """查询某个会话的全部消息"""
        sql = """
        SELECT
            id,
            session_id,
            role,
            content,
            question,
            answer,
            retrieved_context,
            retrieved_chunk_ids,
            metadata,
            created_at
        FROM chat_messages
        WHERE session_id = %s
        ORDER BY id ASC;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql, (session_id,))
                rows = cur.fetchall()
                return [dict(row) for row in rows]
        finally:
            conn.close()
            
    def fetch_all_leaf_chunks_for_bm25(self) -> list[dict[str, Any]]:
        """
        取全部叶子块，供 BM25 建索引使用
        """
        sql = """
        SELECT
            c.id AS chunk_id,
            c.doc_id,
            c.chunk_index,
            c.level,
            c.parent_chunk_id,
            c.is_leaf,
            c.section_title,
            c.page_no,
            c.text,
            c.text_preview,
            c.token_count,
            c.metadata,
            c.milvus_chunk_id,

            d.filename,
            d.title,
            d.source_type,
            d.category,
            d.file_path
        FROM chunks c
        JOIN documents d ON c.doc_id = d.id
        WHERE c.is_leaf = TRUE
        ORDER BY c.id;
        """
        conn = self.get_connection()
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(sql)
                rows = cur.fetchall()
                return [dict(row) for row in rows]
        finally:
            conn.close()