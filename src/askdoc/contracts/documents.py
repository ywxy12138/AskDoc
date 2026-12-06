from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class IngestDocumentRequest(BaseModel):
    file_name: str = Field(min_length=1)
    content: str = Field(min_length=1)


class IngestDocumentResponse(BaseModel):
    job_id: UUID
    status: str


class ListedDocument(BaseModel):
    job_id: UUID
    file_name: str
    created_at: datetime


class ListDocumentsResponse(BaseModel):
    items: list[ListedDocument]
    total: int
    limit: int
    offset: int
