"""
FastAPI 应用入口
定义 API 路由和中间件配置
"""
from __future__ import annotations

import os
# 必须放在导入 sentence_transformers / transformers / backend.api.* 之前
os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ["TRANSFORMERS_CACHE"] = r"D:\hf_cache\transformers"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = r"D:\hf_cache\sentence_transformers"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from fastapi import FastAPI
# 这里管理路由接口，以后想用就必须在这里导入
from backend.api.chat import router as chat_router  # 问答接口路由
from backend.api.ingest import router as ingest_router  # 数据入库接口路由
from backend.api.health import router as health_router  # 健康检查接口路由
from backend.api.documents import router as documents_router  # 文档管理接口路由

# 创建 FastAPI 应用实例
app = FastAPI(
    title="Study RAG API",
    version="0.1.0",
    description="LangGraph + Milvus + PostgreSQL based personal study RAG system",
)

# 注册路由模块 tag是给给接口分组用的 专门给 API 文档界面看的
app.include_router(chat_router, prefix="/api/chat", tags=["chat"])  # /api/chat/*
app.include_router(ingest_router, prefix="/api/ingest", tags=["ingest"])  # /api/ingest/*
app.include_router(health_router, prefix="/api/health", tags=["health"])  # /api/health/*
app.include_router(documents_router, prefix="/api/documents", tags=["documents"])  # /api/documents/*


@app.get("/")
def root():
    """根路径，返回服务状态"""
    return {
        "message": "Study RAG API is running"
    }