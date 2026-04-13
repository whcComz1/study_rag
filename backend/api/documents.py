from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas.document import (
    DocumentItem,
    DocumentListResponse,
    DocumentDetailResponse,
    DeleteDocumentResponse,
)
from backend.services.document_service import DocumentService

router = APIRouter()
document_service = DocumentService()


@router.get("", response_model=DocumentListResponse)
def list_documents():
    docs = document_service.list_documents()
    return DocumentListResponse(
        documents=[DocumentItem(**doc) for doc in docs]
    )


@router.get("/{doc_id}", response_model=DocumentDetailResponse)
def get_document_detail(doc_id: int):
    document, chunks = document_service.get_document_detail(doc_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")

    return DocumentDetailResponse(
        document=DocumentItem(**document),
        chunks=chunks,
    )


@router.delete("/{doc_id}", response_model=DeleteDocumentResponse)
def delete_document(doc_id: int):
    deleted = document_service.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")

    return DeleteDocumentResponse(
        success=True,
        message="Document deleted successfully.",
        document_id=doc_id,
    )