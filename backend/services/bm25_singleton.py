"""
BM25 单例服务

保证全局只有一个 BM25Service 实例：
- 避免重复 load
- 避免状态不一致
- 避免 pickle 被覆盖
"""

from backend.services.bm25_service import BM25Service

# 全局唯一实例
bm25_service = BM25Service()