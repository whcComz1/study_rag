"""
检索服务
实现 Dense + BM25 双路检索、融合、父块回溯和上下文构建
"""

from __future__ import annotations
from backend.services.reranker_service import RerankerService
import re
from typing import Any

from backend.config import TOP_K
from backend.services.embedding_service import EmbeddingService
from backend.services.milvus_service import MilvusService
from backend.services.postgres_service import PostgresService
from backend.services.bm25_singleton import bm25_service


class RetrievalService:
    def __init__(self) -> None:
        self.reranker_service = RerankerService()
        self.embedding_service = EmbeddingService()
        self.milvus_service = MilvusService()
        self.postgres_service = PostgresService()

    # 整个 RAG 的入口函数
    def retrieve(
            self,
            question: str,
            top_k: int = TOP_K,
    ) -> tuple[list[dict], list[dict], str]:

        dense_hits = []
        sparse_hits = []
        candidates = []
        retrieval_mode = "empty"

        # ========================
        # 1. Dense 检索
        # ========================
        try:
            dense_hits = self._dense_search(question, top_k=top_k)
        except Exception as e:
            print(f"[WARN] Dense search failed: {e}")
            dense_hits = []

        # ========================
        # 2. BM25 检索
        # ========================
        try:
            sparse_hits = self._bm25_search(question, top_k=top_k)
        except Exception as e:
            print(f"[WARN] BM25 search failed: {e}")
            sparse_hits = []

        # ========================
        # 3. 决定召回路径
        # ========================
        if dense_hits and sparse_hits:
            candidates = self._fuse_dense_bm25_rrf(
                dense_hits=dense_hits,
                sparse_hits=sparse_hits,
                top_k=max(top_k * 3, 10),
                rrf_k=60,
            )
            retrieval_mode = "hybrid"

        elif dense_hits:
            candidates = dense_hits[:max(top_k * 3, 10)]
            retrieval_mode = "dense_only"

        elif sparse_hits:
            candidates = sparse_hits[:max(top_k * 3, 10)]
            retrieval_mode = "bm25_only"

        else:
            print("[WARN] No retrieval results (dense + bm25 both empty)")
            return [], [], "empty"

        # ========================
        # 4. reranker 精排（可降级）
        # ========================
        try:
            reranked_hits = self.reranker_service.rerank(
                query=question,
                candidates=candidates,
                top_k=top_k,
            )
        except Exception as e:
            print(f"[WARN] Reranker failed: {e}")
            reranked_hits = candidates[:top_k]

            if retrieval_mode == "hybrid":
                retrieval_mode = "hybrid_no_rerank"
            elif retrieval_mode == "dense_only":
                retrieval_mode = "dense_no_rerank"
            elif retrieval_mode == "bm25_only":
                retrieval_mode = "bm25_no_rerank"

        # ========================
        # 5. 标记最终排序
        # ========================
        for idx, hit in enumerate(reranked_hits, start=1):
            hit["final_rank"] = idx
            hit["final_rank_source"] = (
                "reranker" if "no_rerank" not in retrieval_mode else "fallback"
            )

        # ========================
        # 6. 回表 + 上下文构建
        # ========================
        pg_chunk_ids = [hit["pg_chunk_id"] for hit in reranked_hits]

        leaf_rows = self.postgres_service.fetch_chunks_with_parents_by_ids(pg_chunk_ids)

        merged_context_units = self._merge_to_parent_context(reranked_hits, leaf_rows)

        deduped_context_units = self._deduplicate_and_rank_context_units(
            question=question,
            context_units=merged_context_units,
        )

        return reranked_hits, deduped_context_units, retrieval_mode

    def _dense_search(self, question: str, top_k: int) -> list[dict]:
        query_vector = self.embedding_service.embed_query(question)
        hits = self.milvus_service.search(query_vector=query_vector, top_k=top_k)
        for hit in hits:
            hit["source"] = "dense"  # 给结果打标签
        return hits

    def _bm25_search(self, question: str, top_k: int) -> list[dict]:
        return bm25_service.search(question, top_k=top_k)

    def _fuse_dense_bm25_rrf(
            self,
            dense_hits: list[dict],
            sparse_hits: list[dict],
            top_k: int,
            rrf_k: int = 60,
    ) -> list[dict]:
        """
        使用 RRF (Reciprocal Rank Fusion) 融合 Dense 和 BM25 结果。

        RRF 公式：
            score = sum(1 / (rrf_k + rank))

        说明：
        - rank 从 1 开始
        - 不直接使用原始检索分数
        - 只使用每个检索器中的相对排名
        - 更适合融合不同分布的检索器（如 dense / bm25）

        Args:
            dense_hits: Dense 检索结果
            sparse_hits: BM25 检索结果
            top_k: 最终返回数量
            rrf_k: RRF 平滑参数，常用 60

        Returns:
            融合后的 top_k 结果
        """
        fused: dict[int, dict[str, Any]] = {}

        # 1. 处理 dense 排名
        for rank, hit in enumerate(dense_hits, start=1):
            pg_chunk_id = int(hit["pg_chunk_id"])
            rrf_score = 1.0 / (rrf_k + rank)

            if pg_chunk_id not in fused:
                fused[pg_chunk_id] = dict(hit)
                fused[pg_chunk_id]["dense_rank"] = rank
                fused[pg_chunk_id]["bm25_rank"] = None
                fused[pg_chunk_id]["dense_rrf"] = rrf_score
                fused[pg_chunk_id]["bm25_rrf"] = 0.0
            else:
                fused[pg_chunk_id]["dense_rank"] = rank
                fused[pg_chunk_id]["dense_rrf"] = rrf_score

        # 2. 处理 bm25 排名
        for rank, hit in enumerate(sparse_hits, start=1):
            pg_chunk_id = int(hit["pg_chunk_id"])
            rrf_score = 1.0 / (rrf_k + rank)

            if pg_chunk_id not in fused:
                fused[pg_chunk_id] = dict(hit)
                fused[pg_chunk_id]["dense_rank"] = None
                fused[pg_chunk_id]["bm25_rank"] = rank
                fused[pg_chunk_id]["dense_rrf"] = 0.0
                fused[pg_chunk_id]["bm25_rrf"] = rrf_score
            else:
                fused[pg_chunk_id]["bm25_rank"] = rank
                fused[pg_chunk_id]["bm25_rrf"] = rrf_score

        # 3. 计算最终 RRF 分数
        fused_hits = []
        for _, item in fused.items():
            final_rrf = item.get("dense_rrf", 0.0) + item.get("bm25_rrf", 0.0)
            item["score"] = final_rrf
            item["fused_score"] = final_rrf
            item["fusion_method"] = "rrf"
            fused_hits.append(item)

        # 4. 按最终 RRF 分数排序
        fused_hits.sort(key=lambda x: x["score"], reverse=True)

        # 给 RRF 阶段结果加排序字段
        for idx, item in enumerate(fused_hits, start=1):
            item["rrf_rank"] = idx

        return fused_hits[:top_k]

    def _merge_to_parent_context(self, hits: list[dict], leaf_rows: list[dict]) -> list[dict]:
        """
        将叶子块命中结果映射为最终上下文单元。

        重构后的策略：
        - 不再“无脑 parent 优先”
        - 在 self / parent / grandparent 之间择优
        - 优先保留真正有信息量的块
        """
        hit_map = {int(hit["pg_chunk_id"]): hit for hit in hits}
        merged: dict[int, dict[str, Any]] = {}

        for row in leaf_rows:
            leaf_id = int(row["chunk_id"])
            hit = hit_map.get(leaf_id)
            if not hit:
                continue

            candidates = []

            # 1. self 候选
            self_text = row.get("text") or ""
            self_section = row.get("section_title") or ""
            candidates.append({
                "context_chunk_id": int(row["chunk_id"]),
                "level": int(row["level"]),
                "text": self_text,
                "section_title": self_section,
                "relation": "self",
            })

            # 2. parent 候选
            if row.get("parent_id") is not None:
                candidates.append({
                    "context_chunk_id": int(row["parent_id"]),
                    "level": int(row["parent_level"]),
                    "text": row.get("parent_text") or "",
                    "section_title": row.get("parent_section_title") or "",
                    "relation": "parent",
                })

            # 3. grandparent 候选
            if row.get("grandparent_id") is not None:
                candidates.append({
                    "context_chunk_id": int(row["grandparent_id"]),
                    "level": int(row["grandparent_level"]),
                    "text": row.get("grandparent_text") or "",
                    "section_title": row.get("grandparent_section_title") or "",
                    "relation": "grandparent",
                })

            # 4. 选出最适合做 context 的候选
            chosen = max(
                candidates,
                key=lambda x: self._context_candidate_quality(x["text"], x["section_title"], x["relation"])
            )

            chosen_id = int(chosen["context_chunk_id"])

            if chosen_id not in merged:
                merged[chosen_id] = {
                    "context_chunk_id": chosen_id,
                    "level": int(chosen["level"]),
                    "text": chosen["text"] or "",
                    "section_title": chosen["section_title"] or "",
                    "filename": row["filename"],
                    "title": row["title"],
                    "category": row["category"],
                    "page_no": row["page_no"],
                    "relation": chosen["relation"],
                    "matched_leaf_ids": [leaf_id],
                    "scores": [float(hit["score"])],
                    "best_score": float(hit["score"]),
                    "best_final_rank": int(hit.get("final_rank", 9999)),
                    "best_reranker_score": float(hit.get("reranker_score", 0.0)),
                }
            else:
                merged[chosen_id]["matched_leaf_ids"].append(leaf_id)
                merged[chosen_id]["scores"].append(float(hit["score"]))
                merged[chosen_id]["best_score"] = max(
                    merged[chosen_id]["best_score"],
                    float(hit["score"]),
                )
                merged[chosen_id]["best_final_rank"] = min(
                    merged[chosen_id]["best_final_rank"],
                    int(hit.get("final_rank", 9999)),
                )
                merged[chosen_id]["best_reranker_score"] = max(
                    merged[chosen_id]["best_reranker_score"],
                    float(hit.get("reranker_score", 0.0)),
                )

            # 把命中的排序信息保留下来，方便调试
            if "hit_details" not in merged[chosen_id]:
                merged[chosen_id]["hit_details"] = []

            merged[chosen_id]["hit_details"].append({
                "leaf_id": leaf_id,
                "final_rank": hit.get("final_rank"),
                "reranker_score": hit.get("reranker_score"),
                "rrf_rank": hit.get("rrf_rank"),
            })

        merged_list = list(merged.values())

        # 优先按 reranker 后最终顺序排序，再看 reranker score，再看 best_score
        merged_list.sort(
            key=lambda x: (
                x["best_final_rank"],
                -x["best_reranker_score"],
                -x["best_score"],
            )
        )
        return merged_list
    """
    question: 问题
    context_units: 合并完的父块
    返回：
        去重并重排序后的父块
    """

    def _deduplicate_and_rank_context_units(self, question: str, context_units: list[dict]) -> list[dict]:
        """
        去重 + 轻量排序 + 长度预算控制

        重构后策略：
        - 用 context_chunk_id 去重，不再靠 filename::section_title
        - 以 reranker 后顺序为主，结构质量分为辅
        - 最多保留 3 个 context units
        - 控制总长度，避免 context 膨胀
        """
        if not context_units:
            return []

        best_by_context_id: dict[str, dict] = {}

        for unit in context_units:
            score = self._score_context_unit(question, unit)
            unit["rerank_score"] = score

            context_key = f"{unit['filename']}::{unit['context_chunk_id']}"
            if context_key not in best_by_context_id:
                best_by_context_id[context_key] = unit
            else:
                if score > best_by_context_id[context_key]["rerank_score"]:
                    best_by_context_id[context_key] = unit

        deduped = list(best_by_context_id.values())

        # 先按最终质量排序
        deduped.sort(
            key=lambda x: (
                x.get("best_final_rank", 9999),
                -x.get("best_reranker_score", 0.0),
                -x["rerank_score"],
            )
        )

        # 长度预算控制
        selected = []
        total_chars = 0
        max_units = 3
        max_total_chars = 3200

        for unit in deduped:
            text_len = len(unit.get("text", "") or "")
            if len(selected) >= max_units:
                break
            if selected and total_chars + text_len > max_total_chars:
                continue

            selected.append(unit)
            total_chars += text_len

        return selected

    def _score_context_unit(self, question: str, unit: dict) -> float:
        """
        对 context unit 做轻量评分。

        注意：
        - 不再使用 definition_patterns
        - 不再用特定领域词表
        - 只依赖通用结构信号 + 已有排序信号
        """
        text = (unit.get("text") or "").strip()

        base_score = float(unit.get("best_score", 0.0))
        reranker_score = float(unit.get("best_reranker_score", 0.0))
        final_rank = int(unit.get("best_final_rank", 9999))
        matched_leaf_count = len(unit.get("matched_leaf_ids", []))

        bonus = 0.0

        # 1. reranker 后顺序优先
        if final_rank == 1:
            bonus += 0.12
        elif final_rank == 2:
            bonus += 0.08
        elif final_rank == 3:
            bonus += 0.04

        # 2. reranker 分数轻量加成
        bonus += min(reranker_score * 0.08, 0.10)

        # 3. 多个叶子共同支持，轻量加成
        bonus += min(matched_leaf_count * 0.01, 0.03)

        # 4. 过短文本惩罚（通常是标题块）
        text_len = len(text)
        if text_len < 30:
            bonus -= 0.25
        elif text_len < 80:
            bonus -= 0.10
        elif text_len > 150:
            bonus += 0.03

        # 5. 纯标题块惩罚
        if self._looks_like_heading_only(text):
            bonus -= 0.30

        # 6. 表格 / 代码块轻量惩罚
        if self._looks_like_table(text):
            bonus -= 0.08

        if self._looks_like_code_or_command(text):
            bonus -= 0.06

        return base_score + bonus

    @staticmethod
    def _looks_like_heading_only(text: str) -> bool:
        """
        判断是否像“只有标题，没有正文”的块
        """
        text = (text or "").strip()
        if not text:
            return True

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return True

        # 只有 1 行且是 markdown 标题
        if len(lines) == 1 and lines[0].startswith("#"):
            return True

        # 总体太短，并且第一行像标题
        if len(text) < 25 and lines[0].startswith("#"):
            return True

        return False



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
        """
        通用代码/命令块判断，不依赖 конкрет领域词
        """
        text = (text or "").strip()
        if not text:
            return False

        # fenced code block
        if "```" in text:
            return True

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return False

        code_like_count = 0
        for line in lines[:12]:
            if any(sig in line for sig in ["{", "}", ";", "()", "import ", "class ", "def ", "public ", "private "]):
                code_like_count += 1

        # 代码特征行比例较高
        if code_like_count >= max(2, len(lines[:12]) // 3):
            return True

        return False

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
    上下文选择分数: {unit.get('rerank_score', unit['best_score']):.6f}
    最终命中排序: {unit.get('best_final_rank', 'N/A')}
    内容:
    {unit['text']}"""
            context_parts.append(block)

        return "\n\n".join(context_parts)

    def _context_candidate_quality(self, text: str, section_title: str, relation: str) -> float:
        """
        给 self / parent / grandparent 三种候选块打一个轻量“结构质量分”。

        注意：
        - 这里只做结构判断，不做强语义硬编码
        - 目标是避免“完整叶子块被空标题父块覆盖”
        """
        text = (text or "").strip()
        section_title = (section_title or "").strip()

        score = 0.0

        length = len(text)

        # 太短通常是纯标题或空块
        if length >= 120:
            score += 1.0
        elif length >= 40:
            score += 0.5
        else:
            score -= 0.8

        # 如果正文和标题几乎一样，说明很可能只是标题块
        if text and section_title:
            normalized_text = text.replace("#", "").replace("*", "").strip()
            normalized_section = section_title.replace("#", "").replace("*", "").strip()
            if normalized_text == normalized_section or normalized_text.endswith(normalized_section):
                score -= 0.8

        # 纯标题块惩罚
        if self._looks_like_heading_only(text):
            score -= 1.0

        # 纯表格 / 纯代码块轻微惩罚
        if self._looks_like_table(text):
            score -= 0.3

        if self._looks_like_code_or_command(text):
            score -= 0.25

        # parent / grandparent 不再天然加分，只做很弱偏好
        if relation == "self":
            score += 0.15
        elif relation == "parent":
            score += 0.05
        elif relation == "grandparent":
            score -= 0.05

        return score