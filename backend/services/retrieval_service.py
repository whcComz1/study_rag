"""
检索服务
实现向量检索后的上下文构建、去重和重排序逻辑
"""
from __future__ import annotations

import re

from backend.config import TOP_K
from backend.services.embedding_service import EmbeddingService
from backend.services.milvus_service import MilvusService
from backend.services.postgres_service import PostgresService


class RetrievalService:
    """
    检索服务类
    负责向量检索后的上下文构建、去重、重排序和格式化
    """
    def __init__(self) -> None:
        self.embedding_service = EmbeddingService()
        self.milvus_service = MilvusService()
        self.postgres_service = PostgresService()

    def retrieve(self, question: str, top_k: int = TOP_K) -> tuple[list[dict], list[dict]]:
        """
        完整的检索流程：向量检索 → 获取上下文 → 去重排序
        
        Args:
            question: 用户问题
            top_k: 检索的向量数量
            
        Returns:
            (hits, deduped_context_units) 原始检索结果和去重后的上下文单元
        """
        # 1. 将问题转为向量
        query_vector = self.embedding_service.embed_query(question)
        
        # 2. 在 Milvus 中检索相似向量
        hits = self.milvus_service.search(query_vector=query_vector, top_k=top_k)

        # 3. 从 PostgreSQL 获取完整文本（包含父子层级信息）
        pg_chunk_ids = [hit["pg_chunk_id"] for hit in hits]
        leaf_rows = self.postgres_service.fetch_chunks_with_parents_by_ids(pg_chunk_ids)

        # 4. 合并到父级上下文（优先使用 L2 层级）
        merged_context_units = self._merge_to_parent_context(hits, leaf_rows)
        
        # 5. 去重和重排序
        deduped_context_units = self._deduplicate_and_rank_context_units(
            question=question,
            context_units=merged_context_units,
        )
        return hits, deduped_context_units

    def _merge_to_parent_context(self, hits: list[dict], leaf_rows: list[dict]) -> list[dict]:
        """
        将叶子节点的检索结果合并到父级上下文
        
        优先级：L2 parent > L1 grandparent > leaf itself
        这样可以提供更完整的上下文，而不是零散的片段
        
        Args:
            hits: Milvus 检索结果
            leaf_rows: 从 PostgreSQL 获取的叶子分块数据
            
        Returns:
            合并后的上下文单元列表
        """
        hit_map = {hit["pg_chunk_id"]: hit for hit in hits}
        merged = {}

        for row in leaf_rows:
            leaf_id = row["chunk_id"]
            hit = hit_map.get(leaf_id)
            if not hit:
                continue

            # 优先级：L2 parent > L1 grandparent > leaf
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

            # 如果该上下文单元已存在，则累加匹配信息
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
                    "relation": relation,  # 匹配方式：parent/grandparent/self
                    "matched_leaf_ids": [leaf_id],
                    "scores": [float(hit["score"])],
                    "best_score": float(hit["score"]),
                }
            else:
                # 累加匹配信息
                merged[chosen_id]["matched_leaf_ids"].append(leaf_id)
                merged[chosen_id]["scores"].append(float(hit["score"]))
                merged[chosen_id]["best_score"] = max(
                    merged[chosen_id]["best_score"],
                    float(hit["score"]),
                )

        # 按最佳分数降序排序
        merged_list = list(merged.values())
        merged_list.sort(key=lambda x: x["best_score"], reverse=True)
        return merged_list

    def _deduplicate_and_rank_context_units(self, question: str, context_units: list[dict]) -> list[dict]:
        """
        进一步去重和排序：
        1. 同 section 去重（只保留最优的一个）
        2. 对表格块/命令块降权
        3. 对定义性段落加权
        4. 最终只保留前 2 个最优父块，避免 context 太长
        
        Args:
            question: 用户问题
            context_units: 上下文单元列表
            
        Returns:
            去重排序后的前 2 个上下文单元
        """
        if not context_units:
            return []

        # 先按 section 分组，只保留每个 section 里最优的一个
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

        # 再整体排序
        deduped = list(best_by_section.values())
        deduped.sort(key=lambda x: x["rerank_score"], reverse=True)

        # 最多保留前 2 个，避免 context 太杂
        return deduped[:2]

    def _score_context_unit(self, question: str, unit: dict) -> float:
        """
        轻量级启发式重排序算法：
        - 基础分来自 best_score（向量相似度）
        - 定义性段落加分
        - 纯表格/命令块降分
        - 问题关键词命中加分
        
        Args:
            question: 用户问题
            unit: 上下文单元
            
        Returns:
            重排序后的分数
        """
        text = unit["text"] or ""
        base_score = float(unit["best_score"])

        bonus = 0.0

        # 1. 定义性段落加分（包含"是什么"、"是指"等关键词）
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

        # 2. 含明显标题加分（以 # 开头）
        if text.strip().startswith("#"):
            bonus += 0.05

        # 3. 纯表格块降分
        if self._looks_like_table(text):
            bonus -= 0.10

        # 4. 纯命令/代码块降分
        if self._looks_like_code_or_command(text):
            bonus -= 0.08

        # 5. 问题关键词命中加分
        for kw in self._extract_keywords(question):
            if kw and kw in text:
                bonus += 0.03

        # 6. 叶子命中数多一点点加分
        bonus += min(len(unit["matched_leaf_ids"]) * 0.01, 0.03)

        return base_score + bonus

    @staticmethod
    def _extract_keywords(question: str) -> list[str]:
        """
        轻量级关键词提取（按标点符号和空格分割）
        
        Args:
            question: 用户问题
            
        Returns:
            关键词列表（长度 >= 2 的词）
        """
        candidates = re.split(r"[，。！？、\s]+", question)
        return [c.strip() for c in candidates if len(c.strip()) >= 2]

    @staticmethod
    def _looks_like_table(text: str) -> bool:
        """
        判断文本是否像表格（包含多行 | 符号）
        """
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 2:
            return False
        pipe_lines = sum(1 for line in lines if "|" in line)
        return pipe_lines >= max(2, len(lines) // 2)

    @staticmethod
    def _looks_like_code_or_command(text: str) -> bool:
        """
        判断文本是否像代码或命令（包含 ```、docker run 等特征）
        """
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
        """
        将上下文单元列表格式化为 LLM 可读的文本
        
        Args:
            merged_context_units: 上下文单元列表
            
        Returns:
            格式化后的上下文字符串
        """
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