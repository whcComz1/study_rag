from __future__ import annotations

from pydantic import BaseModel


class IngestRequest(BaseModel):
    limit: int = 100


class IngestResponse(BaseModel):
    success: bool
    message: str
    processed_count: int


class UploadIngestResponse(BaseModel):
    success: bool
    message: str
    document_id: int
    chunk_count: int
    filename: str