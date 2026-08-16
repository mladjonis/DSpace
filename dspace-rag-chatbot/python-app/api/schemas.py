from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _ResponseModel(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class ChatMessage(_RequestModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(_RequestModel):
    messages: List[ChatMessage] = Field(..., min_length=1)
    page: int = Field(default=1, ge=1)
    page_size: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _require_user_turn(self) -> "ChatRequest":
        for turn in self.messages:
            if turn.role == "user":
                return self
        raise ValueError("messages must contain at least one user turn")

    @property
    def effective_query(self) -> str:
        for turn in reversed(self.messages):
            if turn.role == "user":
                return turn.content
        raise ValueError("messages must contain at least one user turn")


class Pagination(_ResponseModel):
    page: int
    page_size: int
    total_results: int
    has_more: bool
    total_results_is_approximate: bool = False


class DocumentChunk(_ResponseModel):
    content: str
    chunk_index: int
    similarity_score: Optional[float] = None
    is_matched: bool = False
    is_first_chunk: bool = False


class Document(_ResponseModel):
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    similarity_score: float
    solr_id: str
    num_chunks: int = 1
    total_chunks_expected: Optional[int] = None
    chunks: Optional[List[DocumentChunk]] = None


class Citation(_ResponseModel):
    document_index: int = Field(..., ge=1)
    quote: str
    verified: Optional[bool] = None


class ChatResponse(_ResponseModel):
    success: bool
    response: str
    documents: List[Document] = Field(default_factory=list)
    query: str
    pagination: Pagination
    num_docs_found: int = 0
    citations: List[Citation] = Field(default_factory=list)
    no_answer: bool = False
    error: Optional[str] = None


class IndexRequest(_RequestModel):
    max_docs: Optional[int] = Field(default=None, ge=1)
    batch_size: Optional[int] = Field(default=None, ge=1)
    clear_first: bool = False


class IndexByIdRequest(_RequestModel):
    resource_ids: Union[str, List[str]]

    @model_validator(mode="after")
    def _non_empty(self) -> "IndexByIdRequest":
        if isinstance(self.resource_ids, str):
            if not self.resource_ids.strip():
                raise ValueError("resource_ids must not be an empty string")
        else:
            if not self.resource_ids:
                raise ValueError("resource_ids list must not be empty")
            for rid in self.resource_ids:
                if not isinstance(rid, str):
                    raise ValueError("All resource_ids must be strings")
        return self


class IndexDeltaRequest(_RequestModel):
    since: Optional[str] = None
    batch_size: Optional[int] = Field(default=None, ge=1)


class IndexReport(_ResponseModel):
    success: bool
    message: str
    indexed: int = 0
    total_chunks: int = 0
    failed: int = 0
    failed_ids: List[str] = Field(default_factory=list)
    total_in_db: Optional[int] = None
    last_indexed_at: Optional[str] = None


class VectorDBStats(_ResponseModel):
    collection: str
    vector_size: Optional[int] = None
    points_count: int = 0
    parent_count: Optional[int] = None


class EmbeddingInfo(_ResponseModel):
    source: Literal["openai", "sentence_transformers"]
    model: str
    dimension: Optional[int] = None


class CacheMetricCounters(_ResponseModel):
    hits: int = Field(default=0, ge=0)
    misses: int = Field(default=0, ge=0)
    writes: int = Field(default=0, ge=0)
    errors: int = Field(default=0, ge=0)


class CacheInfo(_ResponseModel):
    enabled: bool
    connected: bool = False
    host: Optional[str] = None
    port: Optional[int] = None
    namespace: Optional[str] = None
    last_error: Optional[str] = None
    metrics: Dict[str, CacheMetricCounters] = Field(default_factory=dict)


class SolrInfo(_ResponseModel):
    collection: str
    field_count: Optional[int] = None


class StatsResponse(_ResponseModel):
    vector_db: VectorDBStats
    embedding: EmbeddingInfo
    cache: CacheInfo
    solr: SolrInfo
    last_indexed_at: Optional[str] = None


class ResetResponse(_ResponseModel):
    success: bool
    message: str


class HealthResponse(_ResponseModel):
    status: Literal["healthy", "degraded"] = "healthy"
    service: str = "DSpace RAG Chatbot"


__all__ = [
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "Citation",
    "Document",
    "DocumentChunk",
    "HealthResponse",
    "IndexByIdRequest",
    "IndexDeltaRequest",
    "IndexRequest",
    "IndexReport",
    "Pagination",
    "ResetResponse",
    "StatsResponse",
    "VectorDBStats",
    "EmbeddingInfo",
    "CacheInfo",
    "CacheMetricCounters",
    "SolrInfo",
]
