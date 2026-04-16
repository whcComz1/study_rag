"""
BM25 稀疏检索服务
基于 PostgreSQL 中的叶子块构建本地 BM25 索引
"""

from __future__ import annotations

from typing import Any

import jieba
from rank_bm25 import BM25Okapi

from backend.services.postgres_service import PostgresService


class BM25Service:
    def __init__(self) -> None:
        self.postgres_service = PostgresService()

        self._bm25 = None
        self._rows: list[dict[str, Any]] = []
        self._tokenized_corpus: list[list[str]] = []

    def _tokenize(self, text: str) -> list[str]:
        """
        中文分词 + 简单清洗
        """
        if not text:
            return []
        tokens = [tok.strip() for tok in jieba.lcut(text) if tok.strip()]
        return tokens

    def build_index(self) -> None:
        """
        从 PostgreSQL 读取所有叶子块并构建 BM25 索引
        """
        rows = self.postgres_service.fetch_all_leaf_chunks_for_bm25()
        self._rows = rows
        self._tokenized_corpus = [self._tokenize(row["text"]) for row in rows]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def ensure_index(self) -> None:
        """
        懒构建索引
        """
        if self._bm25 is None:
            self.build_index()

    def refresh_index(self) -> None:
        """
        强制重建索引
        适合文档上传/删除后调用
        """
        self.build_index()

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        BM25 检索

        Returns:
            返回格式尽量对齐 dense 检索，方便后续融合
        """
        self.ensure_index()

        if self._bm25 is None or not self._rows:
            return []
        # 对用户问题中文分词
        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        scores = self._bm25.get_scores(tokenized_query)

        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in indexed_scores[:top_k]:
            row = self._rows[idx]
            results.append(
                {
                    "source": "bm25",
                    "score": float(score),
                    "pg_chunk_id": int(row["chunk_id"]),
                    "doc_id": int(row["doc_id"]),
                    "chunk_index": int(row["chunk_index"]),
                    "level": int(row["level"]),
                    "page_no": int(row["page_no"]) if row["page_no"] is not None else -1,
                    "is_leaf": bool(row["is_leaf"]),
                    "filename": row.get("filename"),
                    "section_title": row.get("section_title"),
                    "file_path": row.get("file_path"),
                    "text_preview": row.get("text_preview") or (row.get("text") or "")[:200],
                }
            )

        return results