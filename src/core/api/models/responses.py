"""
Response models for API endpoints.
"""

from datetime import datetime
from typing import Any, Optional
from enum import Enum
from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    timestamp: datetime
    version: str


class FileIngestionResponse(BaseModel):
    """Response model for file ingestion."""
    message: str
    files_processed: int
    chunks_created: int
    table_name: str
    timestamp: datetime


class StructuredDataIngestionResponse(BaseModel):
    """Response model for structured data ingestion."""
    message: str
    table_name: str
    total_rows: int
    inserted_rows: int
    columns: list[str]
    timestamp: datetime


class StructuredDataDeletionResponse(BaseModel):
    """Response model for structured data deletion."""
    message: str
    table_name: str
    rows_deleted: int
    timestamp: datetime


class QueryResult(BaseModel):
    """Single query result."""
    content: str
    metadata: dict[str, Any]
    score: float


class VectorQueryResponse(BaseModel):
    """Response model for vector store queries."""
    results: list[QueryResult]
    query: str
    total_results: int
    timestamp: datetime


class SQLQueryResponse(BaseModel):
    """Response model for SQL queries."""
    results: list[dict[str, Any]]
    sql_query: str
    natural_language_query: str
    row_count: int
    columns: list[str]
    timestamp: datetime


class AgentQueryResponse(BaseModel):
    """Response model for RAG agent queries."""
    answer: str
    query: str
    sources: dict[str, bool]
    sql_query: Optional[str] = None
    timestamp: datetime


class PollerStatus(str, Enum):
    """Status of a poller task."""
    RUNNING = "running"
    STOPPED = "stopped"
    ERROR = "error"


class PollerInfo(BaseModel):
    """Information about a poller task."""
    poller_id: str
    status: str
    folder_path: Optional[str]
    poll_interval: int
    last_poll: Optional[datetime]
    next_poll: Optional[datetime]
    files_processed: int
    errors: list[str]
    created_at: datetime


class PollerStartResponse(BaseModel):
    """Response for starting a poller."""
    poller_id: str
    message: str
    status: str


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str
    detail: Optional[str] = None
    timestamp: datetime

