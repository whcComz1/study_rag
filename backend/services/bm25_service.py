"""
BM25 稀疏检索服务（增强版）

能力：
1. ✅ 持久化（pickle）
2. ✅ 启动直接加载（避免冷启动 rebuild）
3. ✅ 增量更新（新增文档时不依赖全量 rebuild）
"""

from __future__ import annotations

from typing import Any
import os
import pickle

import jieba
from rank_bm25 import BM25Okapi

from backend.services.postgres_service import PostgresService
from backend.config import BASE_DIR


class BM25Service:
    def __init__(self) -> None:
        self.postgres_service = PostgresService()

        # ========================
        # 核心数据结构
        # ========================
        self._bm25: BM25Okapi | None = None
        self._rows: list[dict[str, Any]] = []
        self._tokenized_corpus: list[list[str]] = []

        # ========================
        # 持久化路径
        # ========================
        self._state_path = BASE_DIR / "data" / "bm25_state.pkl"

        # 初始化时尝试加载
        self._load_or_build()

    # ========================
    # 分词
    # ========================
    def _tokenize(self, text: str) -> list[str]:
        """
        中文分词 + 清洗
        """
        if not text:
            return []
        return [tok.strip() for tok in jieba.lcut(text) if tok.strip()]

    # ========================
    # 加载 or 构建
    # ========================
    def _load_or_build(self) -> None:
        """
        优先加载本地 BM25 索引，否则全量构建
        """
        if os.path.exists(self._state_path):
            try:
                self._load()
                print("[BM25] Loaded from local cache")
                return
            except Exception as e:
                print(f"[BM25] Load failed, fallback to rebuild: {e}")

        # fallback
        self.build_index()
        self._save()

    # ========================
    # 保存
    # ========================
    def _save(self) -> None:
        """
        将 BM25 状态持久化到本地
        """
        try:
            with open(self._state_path, "wb") as f:
                pickle.dump(
                    {
                        "bm25": self._bm25,
                        "rows": self._rows,
                        "corpus": self._tokenized_corpus,
                    },
                    f,
                )
            print("[BM25] Saved index to disk")
        except Exception as e:
            print(f"[BM25] Save failed: {e}")

    # ========================
    # 加载
    # ========================
    def _load(self) -> None:
        """
        从本地加载 BM25 状态
        """
        with open(self._state_path, "rb") as f:
            data = pickle.load(f)

        self._bm25 = data["bm25"]
        self._rows = data["rows"]
        self._tokenized_corpus = data["corpus"]

    # ========================
    # 全量构建
    # ========================
    def build_index(self) -> None:
        """
        从 PostgreSQL 全量构建 BM25
        """
        rows = self.postgres_service.fetch_all_leaf_chunks_for_bm25()

        self._rows = rows
        self._tokenized_corpus = [
            self._tokenize(row["text"]) for row in rows
        ]

        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

        print(f"[BM25] Built index with {len(self._rows)} chunks")

    # ========================
    # 强制刷新（全量）
    # ========================
    def refresh_index(self) -> None:
        """
        全量重建 + 持久化
        （适合删除文档这种复杂情况）
        """
        self.build_index()
        self._save()

    # ========================
    # 增量更新（重点）
    # ========================
    def add_documents(self, new_rows: list[dict[str, Any]]) -> None:
        """
        增量加入新文档（推荐在 ingest 后调用）

        注意：
        BM25Okapi 不支持真正在线更新
        👉 所以这里是：append → 重新构建 → 保存
        """
        if not new_rows:
            return

        print(f"[BM25] Adding {len(new_rows)} new chunks")

        for row in new_rows:
            tokens = self._tokenize(row["text"])

            self._rows.append(row)
            self._tokenized_corpus.append(tokens)

        # ⚠️ 必须重新构建（BM25特性）
        self._bm25 = BM25Okapi(self._tokenized_corpus)

        # 保存
        self._save()

    # ========================
    # 检索
    # ========================
    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        BM25 检索
        """
        if self._bm25 is None or not self._rows:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        scores = self._bm25.get_scores(tokenized_query)

        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for rank, (idx, score) in enumerate(indexed_scores[:top_k], start=1):
            row = self._rows[idx]

            results.append(
                {
                    "source": "bm25",
                    "score": float(score),
                    "bm25_rank": rank,  #  新增：方便调试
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