"""
配置管理模块
从环境变量加载配置，提供全局配置访问
"""
from __future__ import annotations

import os
from dotenv import load_dotenv
from pathlib import Path

# 加载 .env 文件中的环境变量
load_dotenv()

# ================================
# Hugging Face 模型缓存配置
# ================================
HF_HOME = os.getenv("HF_HOME", r"D:\hf_cache")
TRANSFORMERS_CACHE = os.getenv("TRANSFORMERS_CACHE", r"D:\hf_cache\transformers")
SENTENCE_TRANSFORMERS_HOME = os.getenv(
    "SENTENCE_TRANSFORMERS_HOME",
    r"D:\hf_cache\sentence_transformers",
)

# 设置环境变量，控制模型缓存位置
os.environ["HF_HOME"] = HF_HOME
os.environ["TRANSFORMERS_CACHE"] = TRANSFORMERS_CACHE
os.environ["SENTENCE_TRANSFORMERS_HOME"] = SENTENCE_TRANSFORMERS_HOME

# ================================
# LLM 大语言模型配置
# ================================
API_KEY = os.getenv("API_KEY")  # API 密钥
BASE_URL = os.getenv("BASE_URL")  # API 基础 URL
LLM_MODEL = os.getenv("LLM_MODEL", "qwen-plus")  # 模型名称，默认 qwen-plus
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))  # 温度参数

# ================================
# Embedding 向量化配置
# ================================
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")  # 模型名称
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")  # 运行设备（cpu/cuda）
NORMALIZE_EMBEDDINGS = os.getenv("NORMALIZE_EMBEDDINGS", "true").lower() == "true"  # 是否归一化

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ================================
# PostgreSQL 关系数据库配置
# ================================
PG_HOST = os.getenv("PG_HOST", "192.168.100.128")
PG_PORT = int(os.getenv("PG_PORT", "5432"))
PG_DBNAME = os.getenv("PG_DBNAME", "study_rag")
PG_USER = os.getenv("PG_USER", "raguser")
PG_PASSWORD = os.getenv("PG_PASSWORD", "ragpass")

# ================================
# Milvus 向量数据库配置
# ================================
MILVUS_HOST = os.getenv("MILVUS_HOST", "192.168.100.128")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", "embeddings_collection")

# ================================
# 检索配置
# ================================
TOP_K = int(os.getenv("TOP_K", "3"))  # 检索返回的 Top-K 结果数量

# ================================
# 路径配置
# ================================
BASE_DIR = Path(__file__).resolve().parent.parent  # 项目根目录
DATA_DIR = BASE_DIR / "data"  # 数据目录
RAW_DIR = DATA_DIR / "raw"  # 原始文件目录

# 确保目录存在
RAW_DIR.mkdir(parents=True, exist_ok=True)