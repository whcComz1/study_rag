"""
Reranker 精排服务
只使用本地缓存，不访问 Hugging Face 远端
"""

from __future__ import annotations

import os
from sentence_transformers import CrossEncoder


class RerankerService:
    def __init__(self) -> None:
        self.model = None

    def _get_model(self) -> CrossEncoder:
        """
        懒加载 reranker 模型
        强制本地离线加载，避免每次启动/请求时访问 HF 超时
        """
        if self.model is None:
            # 强制离线，避免 transformers/huggingface_hub 再去联网探测
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

            self.model = CrossEncoder(
                "BAAI/bge-reranker-base",
                max_length=512,
                model_kwargs={
                    "local_files_only": True,
                },
            )
        return self.model

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
    ) -> list[dict]:
        """
        对候选结果重排
        """
        if not candidates:
            return []

        model = self._get_model()

        pairs = []
        for item in candidates:
            text = item.get("text_preview") or item.get("text") or ""
            pairs.append([query, text])

        scores = model.predict(pairs)

        reranked = []
        for item, score in zip(candidates, scores):
            new_item = dict(item)
            new_item["reranker_score"] = float(score)
            reranked.append(new_item)

        reranked.sort(key=lambda x: x["reranker_score"], reverse=True)
        return reranked[:top_k]