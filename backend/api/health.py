from __future__ import annotations

from fastapi import APIRouter

from backend.schemas.health import HealthResponse
from backend.services.postgres_service import PostgresService
from backend.services.milvus_service import MilvusService

router = APIRouter()


@router.get("", response_model=HealthResponse)
def health_check():
    postgres_ok = False
    milvus_ok = False

    try:
        pg = PostgresService()
        conn = pg.get_connection()
        conn.close()
        postgres_ok = True
    except Exception:
        postgres_ok = False

    try:
        milvus = MilvusService()
        milvus.connect()
        milvus_ok = True
    except Exception:
        milvus_ok = False

    overall = "ok" if postgres_ok and milvus_ok else "degraded"

    return HealthResponse(
        status=overall,
        postgres=postgres_ok,
        milvus=milvus_ok,
    )