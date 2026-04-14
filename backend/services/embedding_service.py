"""
Embedding 向量化服务
使用 Sentence Transformers 将文本转换为向量表示
"""
from __future__ import annotations

from sentence_transformers import SentenceTransformer

from backend.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DEVICE,
    NORMALIZE_EMBEDDINGS,
)


class EmbeddingService:
    """
    向量化服务类
    负责将文本转换为固定维度的向量表示，用于相似度检索
    """
    #  这个类的  初始化方法
    def __init__(self) -> None:
        # 加载预训练的 embedding 模型（BAAI/bge-m3）
        self.model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=EMBEDDING_DEVICE,
            local_files_only=True,
        )
        self.normalize_embeddings = NORMALIZE_EMBEDDINGS  # 是否归一化向量

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        批量将文本列表转换为向量

        Args:
            texts: 待转换的文本列表
            
        Returns:
            向量列表，每个向量是一个 float 列表
        """
        # 清洗文本（去除多余空格）
        clean_texts = [self._clean_text(text) for text in texts]
        
        # 批量编码为向量
        embeddings = self.model.encode(
            clean_texts,
            normalize_embeddings=self.normalize_embeddings,  # 归一化便于计算余弦相似度
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """
        将单个查询文本转换为向量
        
        Args:
            query: 用户查询文本
            
        Returns:
            单个向量（float 列表）
        """
        clean_query = self._clean_text(query)
        embedding = self.model.encode(
            clean_query,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def get_dimension(self) -> int:
        """
        获取向量维度
        
        Returns:
            向量的维度（例如 bge-m3 是 1024 维）
        """
        return len(self.embed_query("test"))

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        清洗文本：去除首尾空格，合并连续空格
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        if not text:
            return ""
        return " ".join(text.strip().split())