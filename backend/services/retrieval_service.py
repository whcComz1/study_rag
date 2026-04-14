"""
检索服务
实现 Dense + BM25 双路检索、融合、父块回溯和上下文构建
"""

from __future__ import annotations

import re
from typing import Any

from backend.config import TOP_K
from backend.services.embedding_service import EmbeddingService
from backend.services.milvus_service import MilvusService
from backend.services.postgres_service import PostgresService
from backend.services.bm25_service import BM25Service


class RetrievalService:
    def __init__(self) -> None:
        self.embedding_service = EmbeddingService()
        self.milvus_service = MilvusService()
        self.postgres_service = PostgresService()
        self.bm25_service = BM25Service()

    def retrieve(
        self,
        question: str,
        top_k: int = TOP_K,
        dense_weight: float = 0.7,
        bm25_weight: float = 0.3,
    ) -> tuple[list[dict], list[dict]]:
        """
        双路检索：
        1. Dense 检索（Milvus）
        2. BM25 检索（本地稀疏）
        3. 分数归一化后加权融合
        4. 回父块
        5. 去重压缩
        """
        dense_hits = self._dense_search(question, top_k=top_k)
        sparse_hits = self._bm25_search(question, top_k=top_k)

        fused_hits = self._fuse_dense_bm25(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            top_k=top_k,
        )

        pg_chunk_ids = [hit["pg_chunk_id"] for hit in fused_hits]
        leaf_rows = self.postgres_service.fetch_chunks_with_parents_by_ids(pg_chunk_ids)

        merged_context_units = self._merge_to_parent_context(fused_hits, leaf_rows)
        deduped_context_units = self._deduplicate_and_rank_context_units(
            question=question,
            context_units=merged_context_units,
        )
        return fused_hits, deduped_context_units

    def _dense_search(self, question: str, top_k: int) -> list[dict]:
        query_vector = self.embedding_service.embed_query(question)
        hits = self.milvus_service.search(query_vector=query_vector, top_k=top_k)
        for hit in hits:
            hit["source"] = "dense"
        return hits

    def _bm25_search(self, question: str, top_k: int) -> list[dict]:
        return self.bm25_service.search(question, top_k=top_k)

    def _fuse_dense_bm25(
        self,
        dense_hits: list[dict],
        sparse_hits: list[dict],
        dense_weight: float,
        bm25_weight: float,
        top_k: int,
    ) -> list[dict]:
        """
        简单加权融合：
        1. 分别归一化 dense / bm25 分数
        2. 按 pg_chunk_id 聚合
        3. 计算 fused_score
        """
        dense_norm = self._normalize_scores(dense_hits)
        sparse_norm = self._normalize_scores(sparse_hits)

        fused: dict[int, dict[str, Any]] = {}

        for hit in dense_norm:
            pg_chunk_id = int(hit["pg_chunk_id"])
            if pg_chunk_id not in fused:
                fused[pg_chunk_id] = dict(hit)
                fused[pg_chunk_id]["dense_score"] = hit["norm_score"]
                fused[pg_chunk_id]["bm25_score"] = 0.0
            else:
                fused[pg_chunk_id]["dense_score"] = max(
                    fused[pg_chunk_id]["dense_score"],
                    hit["norm_score"],
                )

        for hit in sparse_norm:
            pg_chunk_id = int(hit["pg_chunk_id"])
            if pg_chunk_id not in fused:
                fused[pg_chunk_id] = dict(hit)
                fused[pg_chunk_id]["dense_score"] = 0.0
                fused[pg_chunk_id]["bm25_score"] = hit["norm_score"]
            else:
                fused[pg_chunk_id]["bm25_score"] = max(
                    fused[pg_chunk_id]["bm25_score"],
                    hit["norm_score"],
                )

        fused_hits = []
        for _, item in fused.items():
            fused_score = (
                dense_weight * item.get("dense_score", 0.0)
                + bm25_weight * item.get("bm25_score", 0.0)
            )
            item["score"] = fused_score
            item["fused_score"] = fused_score
            fused_hits.append(item)

        fused_hits.sort(key=lambda x: x["score"], reverse=True)
        return fused_hits[:top_k]

    @staticmethod
    def _normalize_scores(hits: list[dict]) -> list[dict]:
        """
        Min-Max 归一化到 [0, 1]
        """
        if not hits:
            return []

        scores = [float(hit["score"]) for hit in hits]
        min_score = min(scores)
        max_score = max(scores)

        normalized = []
        for hit in hits:
            score = float(hit["score"])
            if max_score == min_score:
                norm_score = 1.0
            else:
                norm_score = (score - min_score) / (max_score - min_score)

            item = dict(hit)
            item["norm_score"] = norm_score
            normalized.append(item)

        return normalized

    def _merge_to_parent_context(self, hits: list[dict], leaf_rows: list[dict]) -> list[dict]:
        hit_map = {hit["pg_chunk_id"]: hit for hit in hits}
        merged = {}

        for row in leaf_rows:
            leaf_id = row["chunk_id"]
            hit = hit_map.get(leaf_id)
            if not hit:
                continue

            if row.get("parent_id"):
                chosen_id = int(row["parent_id"])
                chosen_level = int(row["parent_level"])
                chosen_text = row["parent_text"]
                chosen_section = row["parent_section_title"]
                relation = "parent"
            elif row.get("grandparent_id"):
                chosen_id = int(row["grandparent_id"])
                chosen_level = int(row["grandparent_level"])
                chosen_text = row["grandparent_text"]
                chosen_section = row["grandparent_section_title"]
                relation = "grandparent"
            else:
                chosen_id = int(row["chunk_id"])
                chosen_level = int(row["level"])
                chosen_text = row["text"]
                chosen_section = row["section_title"]
                relation = "self"

            if chosen_id not in merged:
                merged[chosen_id] = {
                    "context_chunk_id": chosen_id,
                    "level": chosen_level,
                    "text": chosen_text or "",
                    "section_title": chosen_section or "",
                    "filename": row["filename"],
                    "title": row["title"],
                    "category": row["category"],
                    "page_no": row["page_no"],
                    "relation": relation,
                    "matched_leaf_ids": [leaf_id],
                    "scores": [float(hit["score"])],
                    "best_score": float(hit["score"]),
                }
            else:
                merged[chosen_id]["matched_leaf_ids"].append(leaf_id)
                merged[chosen_id]["scores"].append(float(hit["score"]))
                merged[chosen_id]["best_score"] = max(
                    merged[chosen_id]["best_score"],
                    float(hit["score"]),
                )

        merged_list = list(merged.values())
        merged_list.sort(key=lambda x: x["best_score"], reverse=True)
        return merged_list

    def _deduplicate_and_rank_context_units(self, question: str, context_units: list[dict]) -> list[dict]:
        if not context_units:
            return []

        best_by_section: dict[str, dict] = {}

        for unit in context_units:
            score = self._score_context_unit(question, unit)
            unit["rerank_score"] = score

            section_key = f"{unit['filename']}::{unit['section_title']}"
            if section_key not in best_by_section:
                best_by_section[section_key] = unit
            else:
                if score > best_by_section[section_key]["rerank_score"]:
                    best_by_section[section_key] = unit

        deduped = list(best_by_section.values())
        deduped.sort(key=lambda x: x["rerank_score"], reverse=True)
        return deduped[:2]

    def _score_context_unit(self, question: str, unit: dict) -> float:
        text = unit["text"] or ""
        base_score = float(unit["best_score"])
        bonus = 0.0

        definition_patterns = [
            r"是什么",
            r"是一个",
            r"是指",
            r"用于",
            r"本质",
            r"作用",
            r"概念",
        ]
        if any(re.search(p, text) for p in definition_patterns):
            bonus += 0.08

        if text.strip().startswith("#"):
            bonus += 0.05

        if self._looks_like_table(text):
            bonus -= 0.10

        if self._looks_like_code_or_command(text):
            bonus -= 0.08

        for kw in self._extract_keywords(question):
            if kw and kw in text:
                bonus += 0.03

        bonus += min(len(unit["matched_leaf_ids"]) * 0.01, 0.03)

        return base_score + bonus

    @staticmethod
    def _extract_keywords(question: str) -> list[str]:
        candidates = re.split(r"[，。！？、\s]+", question)
        return [c.strip() for c in candidates if len(c.strip()) >= 2]

    @staticmethod
    def _looks_like_table(text: str) -> bool:
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 2:
            return False
        pipe_lines = sum(1 for line in lines if "|" in line)
        return pipe_lines >= max(2, len(lines) // 2)

    @staticmethod
    def _looks_like_code_or_command(text: str) -> bool:
        code_signals = [
            "```",
            "docker run",
            "docker volume",
            "docker network",
            "shell",
            "bash",
            "powershell",
        ]
        lowered = text.lower()
        return any(sig.lower() in lowered for sig in code_signals)

    @staticmethod
    def build_context(merged_context_units: list[dict]) -> str:
        context_parts = []

        for i, unit in enumerate(merged_context_units, start=1):
            block = f"""[参考资料 {i}]
文件名: {unit['filename']}
标题: {unit['title']}
分类: {unit['category']}
章节: {unit['section_title']}
页码: {unit['page_no']}
上下文层级: L{unit['level']}
命中方式: {unit['relation']}
匹配叶子块: {unit['matched_leaf_ids']}
最佳相似度分数: {unit['best_score']:.6f}
重排序分数: {unit.get('rerank_score', unit['best_score']):.6f}
内容:
{unit['text']}"""
            context_parts.append(block)

        return "\n\n".join(context_parts)