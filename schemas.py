from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_created: int
    message: str


class DocumentListItem(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentListItem]
    total: int


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    message: str


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="Question to ask")
    doc_id: Optional[str] = Field(None, description="Limit search to specific document")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of chunks to retrieve")


class SourceChunk(BaseModel):
    content: str
    filename: str
    chunk_index: int
    score: float


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceChunk]
    doc_id: Optional[str]
    model_used: str
    processing_time_ms: float


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
