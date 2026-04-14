from __future__ import annotations

from pydantic import BaseModel
from typing import Any
from datetime import datetime

class DocumentItem(BaseModel):
    id: int
    filename: str
    source_type: str
    category: str | None = None  # str或者是None，不填默认是None
    title: str | None = None
    file_path: str
    created_at: datetime | None = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentItem]


class DocumentDetailResponse(BaseModel):
    document: DocumentItem
    chunks: list[dict[str, Any]]


class DeleteDocumentResponse(BaseModel):
    success: bool
    message: str
    document_id: int