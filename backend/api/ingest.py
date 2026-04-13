"""
数据入库 API 路由
处理文档上传和向量化入库请求
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.config import RAW_DIR  # 原始文件存储目录
from backend.schemas.ingest import IngestRequest, IngestResponse, UploadIngestResponse
from backend.services.ingest_service import IngestService  # 数据入库服务

router = APIRouter()

# 创建入库服务实例
ingest_service = IngestService()


@router.post("/run", response_model=IngestResponse)
def run_ingest(req: IngestRequest):
    """
    批量处理待入库的分块
    将 PostgreSQL 中尚未向量化的分块生成 embedding 并写入 Milvus
    
    Args:
        req: 包含处理数量限制的请求对象
        
    Returns:
        处理结果（成功状态、处理数量）
    """
    count = ingest_service.ingest_pending_chunks(limit=req.limit)

    return IngestResponse(
        success=True,
        message="Ingestion completed.",
        processed_count=count,
    )


@router.post("/upload", response_model=UploadIngestResponse)
async def upload_and_ingest_md(file: UploadFile = File(...)):
    """
    上传 Markdown 文件并自动入库
    
    流程：
    1. 验证文件格式（仅支持 .md）
    2. 保存到本地目录
    3. 解析文档并分块
    4. 存入 PostgreSQL
    5. 生成向量并写入 Milvus
    
    Args:
        file: 上传的 Markdown 文件
        
    Returns:
        入库结果（文档ID、分块数量、文件名）
    """
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()

    # 验证文件格式
    if suffix != ".md":
        raise HTTPException(status_code=400, detail="Only .md files are supported for now.")

    save_path = RAW_DIR / filename

    # 保存文件到本地
    content = await file.read()
    save_path.write_bytes(content)

    # 解析、分块、入库、向量化（一站式处理）
    doc_id, chunk_count = ingest_service.ingest_uploaded_markdown(
        file_path=str(save_path),
        filename=filename,
        category="user_upload",
    )

    return UploadIngestResponse(
        success=True,
        message="File uploaded and ingested successfully.",
        document_id=doc_id,
        chunk_count=chunk_count,
        filename=filename,
    )