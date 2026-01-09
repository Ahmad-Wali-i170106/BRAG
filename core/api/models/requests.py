"""
Request models for API endpoints.
"""

from datetime import datetime
from typing import Any, Optional, Literal
from pydantic import BaseModel, Field, field_validator

from core.ingestion.vector_store import ChunkingConfig, ChunkingMethod


class FileIngestionRequest(BaseModel):
    """Request model for file ingestion."""
    table_name: str = Field(default="documents", description="Name of the table to use")
    chunking_config: Optional[ChunkingConfig] = Field(
        default=None, description="Chunking configuration"
    )
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Embedding model name"
    )
    embedding_device: str = Field(
        default="cpu", pattern="^(cpu|cuda)$", description="Device for embeddings"
    )
    db_uri: Optional[str] = Field(
        default=None, description="LanceDB URI (uses env var if not provided)"
    )

    @field_validator("table_name")
    @classmethod
    def validate_table_name(cls, v: str) -> str:
        """Validate table name to prevent injection."""
        if not v or not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Table name must be alphanumeric with underscores or hyphens")
        if len(v) > 100:
            raise ValueError("Table name must be less than 100 characters")
        return v


class StructuredDataIngestionRequest(BaseModel):
    """Request model for structured data ingestion."""
    table_name: str = Field(..., description="Name of the table to create/update")
    explicit_schema: Optional[dict[str, Any]] = Field(
        default=None, description="Explicit schema definition (optional)"
    )
    if_exists: Literal["replace", "append", "fail"] = Field(
        default="replace", description="What to do if table exists"
    )
    batch_size: int = Field(default=1000, ge=1, le=10000, description="Batch size for insertion")


class StructuredDataDeletionRequest(BaseModel):
    """Request model for structured data deletion."""
    condition: Optional[str] = Field(
        default=None, description="Optional WHERE condition (use with caution)"
    )


class VectorQueryRequest(BaseModel):
    """Request model for vector store queries."""
    query: str = Field(..., min_length=1, max_length=1000, description="Search query")
    table_name: str = Field(default="documents", description="Table name to query")
    top_k: int = Field(default=5, ge=1, le=100, description="Number of results to return")
    filter_metadata: Optional[dict[str, Any]] = Field(
        default=None, description="Metadata filters"
    )
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Embedding model name"
    )
    embedding_device: str = Field(
        default="cpu", pattern="^(cpu|cuda)$", description="Device for embeddings"
    )
    db_uri: Optional[str] = Field(
        default=None, description="LanceDB URI"
    )
    reranker_type: Literal["cross_encoder", "cohere", "none"] = Field(
        default="cross_encoder",
        description="Type of reranker to use"
    )
    reranker_model_name: Optional[str] = Field(
        default=None,
        description="Model name for cross-encoder reranker"
    )
    use_reranker: bool = Field(
        default=True,
        description="Whether to use reranking"
    )
    search_type: Literal["similarity", "mmr", "hybrid"] = Field(
        default="similarity",
        description="Type of search: similarity (default), mmr (diverse) or hybrid"
    )
    mmr_lambda: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="MMR lambda parameter (0=more diversity, 1=more relevance)"
    )
    mmr_fetch_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Number of docs to fetch for MMR (default: top_k * 3)"
    )


class SQLQueryRequest(BaseModel):
    """Request model for SQL queries."""
    query: str = Field(..., min_length=1, description="Natural language query")
    table_name: Optional[str] = Field(
        default=None, description="Optional specific table to query"
    )


class AgentQueryRequest(BaseModel):
    """Request model for RAG agent queries."""
    query: str = Field(..., min_length=1, description="Natural language query")


class PollerConfig(BaseModel):
    """Configuration for Google Drive poller."""
    folder_path: Optional[str] = Field(
        default=None, description="Google Drive folder path/ID to monitor"
    )
    poll_interval: int = Field(
        default=1800, ge=60, le=86400,
        description="Poll interval in seconds (min: 60, max: 86400)"
    )
    token_path: str = Field(
        default="token.pickle", description="Path to authentication token"
    )
    credentials_path: str = Field(
        default="credentials.json", description="Path to credentials file"
    )
    supported_mime_types: Optional[list[str]] = Field(
        default=None, description="List of supported MIME types"
    )
    table_name: str = Field(default="documents", description="Table name for storage")
    chunking_config: Optional[ChunkingConfig] = Field(
        default=None, description="Chunking configuration"
    )
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Embedding model name"
    )
    embedding_device: str = Field(
        default="cpu", pattern="^(cpu|cuda)$", description="Device for embeddings"
    )
    db_uri: Optional[str] = Field(
        default=None, description="LanceDB URI"
    )

