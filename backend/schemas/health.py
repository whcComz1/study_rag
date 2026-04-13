from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    postgres: bool
    milvus: bool