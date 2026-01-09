"""
FastAPI server for BRAG (RAG application with Google Drive integration).

This server provides RESTful endpoints for:
- File ingestion into vector store
- Google Drive polling management
- Querying the vector store
"""

import os
import io
import asyncio
import threading
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Literal

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    BackgroundTasks,
    Depends,
    status,
)
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from loguru import logger

from core.data_ingestion import (
    ingest_files,
    FileDataToAdd,
    FileDataToRemove,
    ChunkingConfig,
    ChunkingMethod,
    get_embeddings_model,
)
from core.poll_gdrive import (
    GoogleDrivePoller,
    drive_change_to_file_data,
    DEFAULT_TOKEN_PATH,
    DEFAULT_CREDENTIALS_PATH,
)
from core.query import query_vector_store


# Configure logging
logger.add("logs/server.log", rotation="10 MB", retention="7 days", level="INFO")

# Initialize FastAPI app
app = FastAPI(
    title="BRAG API",
    description="RAG application with Google Drive integration",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state for polling tasks
polling_tasks: dict[str, dict[str, Any]] = {}


# ============================================================================
# Request/Response Models
# ============================================================================

class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    timestamp: datetime
    version: str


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


class FileIngestionResponse(BaseModel):
    """Response model for file ingestion."""
    message: str
    files_processed: int
    chunks_created: int
    table_name: str
    timestamp: datetime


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
        default=DEFAULT_TOKEN_PATH, description="Path to authentication token"
    )
    credentials_path: str = Field(
        default=DEFAULT_CREDENTIALS_PATH, description="Path to credentials file"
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


class PollerStatus(str, Enum):
    """Status of a poller task."""
    RUNNING = "running"
    STOPPED = "stopped"
    ERROR = "error"


class PollerInfo(BaseModel):
    """Information about a poller task."""
    poller_id: str
    status: PollerStatus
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
    status: PollerStatus


class QueryRequest(BaseModel):
    """Request model for querying the vector store."""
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

class QueryResult(BaseModel):
    """Single query result."""
    content: str
    metadata: dict[str, Any]
    score: float


class QueryResponse(BaseModel):
    """Response model for queries."""
    results: list[QueryResult]
    query: str
    total_results: int
    timestamp: datetime


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str
    detail: Optional[str] = None
    timestamp: datetime


# ============================================================================
# Helper Functions
# ============================================================================

def validate_file_size(file: UploadFile, max_size_mb: int = 50) -> None:
    """Validate file size."""
    # Note: FastAPI doesn't provide file size before reading
    # This is a placeholder - in production, consider using Content-Length header
    pass


def get_file_mime_type(filename: str) -> str:
    """Get MIME type from filename."""
    ext = Path(filename).suffix.lower()
    mime_types = {
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".doc": "application/msword",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
    return mime_types.get(ext, "application/octet-stream")


async def run_poller_task(
    poller_id: str,
    config: PollerConfig,
    stop_event: threading.Event
) -> None:
    """Run Google Drive poller in background."""
    try:
        poller = GoogleDrivePoller(
            token_path=config.token_path,
            credentials_path=config.credentials_path,
        )
        
        polling_tasks[poller_id]["status"] = PollerStatus.RUNNING
        polling_tasks[poller_id]["poller"] = poller
        
        while not stop_event.is_set():
            try:
                changes = poller.poll_changes(
                    download_content=True,
                    supported_mime_types=config.supported_mime_types,
                )
                
                if changes:
                    logger.info(f"Poller {poller_id}: Found {len(changes)} changes")
                    files_to_add, files_to_remove = drive_change_to_file_data(changes)
                    
                    # Ingest files
                    ingest_files(
                        db_uri=config.db_uri,
                        table_name=config.table_name,
                        files_to_add=files_to_add,
                        files_to_remove=files_to_remove,
                        chunking_config=config.chunking_config,
                        embedding_model_name=config.embedding_model_name,
                        embedding_device=config.embedding_device,
                    )
                    
                    polling_tasks[poller_id]["files_processed"] += len(files_to_add)
                    polling_tasks[poller_id]["last_poll"] = datetime.now()
                
                # Wait for poll interval or until stopped
                if stop_event.wait(timeout=config.poll_interval):
                    break
                    
            except Exception as e:
                error_msg = str(e)
                logger.error(f"Poller {poller_id} error: {error_msg}")
                polling_tasks[poller_id]["errors"].append(error_msg)
                polling_tasks[poller_id]["status"] = PollerStatus.ERROR
                
                # Wait before retrying
                if stop_event.wait(timeout=60):
                    break
        
        polling_tasks[poller_id]["status"] = PollerStatus.STOPPED
        
    except Exception as e:
        logger.error(f"Poller {poller_id} fatal error: {e}")
        polling_tasks[poller_id]["status"] = PollerStatus.ERROR
        polling_tasks[poller_id]["errors"].append(str(e))


# ============================================================================
# REST API Endpoints
# ============================================================================

@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    """Root endpoint."""
    return {
        "message": "BRAG API",
        "version": "1.0.0",
        "docs": "/api/docs",
    }


@app.get("/health", tags=["Health"], response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        version="1.0.0",
    )


# ============================================================================
# File Ingestion Endpoints
# ============================================================================

@app.post(
    "/api/v1/files",
    tags=["Files"],
    response_model=FileIngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_files_endpoint(
    files: list[UploadFile] = File(..., description="Files to ingest"),
    request: FileIngestionRequest = Depends(),
) -> FileIngestionResponse:
    """
    Ingest one or more files into the vector store.
    
    Supports: PDF, TXT, MD, DOC, DOCX files.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided"
        )
    
    if len(files) > 50:  # Limit batch size
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 50 files per request"
        )
    
    files_to_add = []
    total_chunks = 0
    
    try:
        for file in files:
            # Validate file type
            mime_type = get_file_mime_type(file.filename or "")
            if mime_type == "application/octet-stream":
                logger.warning(f"Skipping file with unknown type: {file.filename}")
                continue
            
            # Read file content
            content_bytes = await file.read()
            if len(content_bytes) > 50 * 1024 * 1024:  # 50MB limit
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File {file.filename} exceeds 50MB limit"
                )
            
            # Create file data
            file_id = str(uuid.uuid4())
            files_to_add.append(
                FileDataToAdd(
                    file_id=file_id,
                    file_name=file.filename or f"file_{file_id}",
                    content=io.BytesIO(content_bytes),
                    mime_type=mime_type,
                )
            )
        
        if not files_to_add:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid files to process"
            )
        
        # Ingest files
        ingest_files(
            db_uri=request.db_uri,
            table_name=request.table_name,
            files_to_add=files_to_add,
            files_to_remove=None,
            chunking_config=request.chunking_config,
            embedding_model_name=request.embedding_model_name,
            embedding_device=request.embedding_device,
        )
        
        # Estimate chunks (rough estimate)
        total_chunks = sum(len(files_to_add) * 10)  # Rough estimate
        
        logger.info(
            f"Ingested {len(files_to_add)} files into table {request.table_name}"
        )
        
        return FileIngestionResponse(
            message="Files ingested successfully",
            files_processed=len(files_to_add),
            chunks_created=total_chunks,
            table_name=request.table_name,
            timestamp=datetime.now(),
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error ingesting files: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest files: {str(e)}"
        )


@app.delete(
    "/api/v1/files/{file_id}",
    tags=["Files"],
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_file(
    file_id: str,
    table_name: str = "documents",
    db_uri: Optional[str] = None,
) -> None:
    """
    Delete a file from the vector store by file_id.
    """
    try:
        files_to_remove = [FileDataToRemove(file_id=file_id, file_name="")]
        
        ingest_files(
            db_uri=db_uri,
            table_name=table_name,
            files_to_add=None,
            files_to_remove=files_to_remove,
        )
        
        logger.info(f"Deleted file {file_id} from table {table_name}")
    
    except Exception as e:
        logger.error(f"Error deleting file {file_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete file: {str(e)}"
        )


# ============================================================================
# Google Drive Poller Endpoints
# ============================================================================

@app.post(
    "/api/v1/pollers",
    tags=["Pollers"],
    response_model=PollerStartResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_poller(
    config: PollerConfig,
    background_tasks: BackgroundTasks,
) -> PollerStartResponse:
    """
    Start a new Google Drive poller task.
    """
    try:
        poller_id = str(uuid.uuid4())
        stop_event = threading.Event()
        
        # Initialize poller task state
        polling_tasks[poller_id] = {
            "status": PollerStatus.RUNNING,
            "config": config,
            "stop_event": stop_event,
            "poller": None,
            "last_poll": None,
            "next_poll": datetime.now(),
            "files_processed": 0,
            "errors": [],
            "created_at": datetime.now(),
        }
        
        # Start background task
        background_tasks.add_task(run_poller_task, poller_id, config, stop_event)
        
        logger.info(f"Started poller {poller_id} for folder {config.folder_path}")
        
        return PollerStartResponse(
            poller_id=poller_id,
            message="Poller started successfully",
            status=PollerStatus.RUNNING,
        )
    
    except Exception as e:
        logger.error(f"Error starting poller: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start poller: {str(e)}"
        )


@app.get(
    "/api/v1/pollers",
    tags=["Pollers"],
    response_model=list[PollerInfo],
)
async def list_pollers() -> list[PollerInfo]:
    """
    List all active poller tasks.
    """
    pollers = []
    for poller_id, task_data in polling_tasks.items():
        next_poll = None
        if task_data["status"] == PollerStatus.RUNNING and task_data.get("last_poll"):
            config = task_data["config"]
            next_poll = task_data["last_poll"].timestamp() + config.poll_interval
        
        pollers.append(
            PollerInfo(
                poller_id=poller_id,
                status=task_data["status"],
                folder_path=task_data["config"].folder_path,
                poll_interval=task_data["config"].poll_interval,
                last_poll=task_data.get("last_poll"),
                next_poll=datetime.fromtimestamp(next_poll) if next_poll else None,
                files_processed=task_data["files_processed"],
                errors=task_data["errors"][-10:],  # Last 10 errors
                created_at=task_data["created_at"],
            )
        )
    
    return pollers


@app.get(
    "/api/v1/pollers/{poller_id}",
    tags=["Pollers"],
    response_model=PollerInfo,
)
async def get_poller(poller_id: str) -> PollerInfo:
    """
    Get information about a specific poller task.
    """
    if poller_id not in polling_tasks:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Poller {poller_id} not found"
        )
    
    task_data = polling_tasks[poller_id]
    config = task_data["config"]
    
    next_poll = None
    if task_data["status"] == PollerStatus.RUNNING and task_data.get("last_poll"):
        next_poll = datetime.fromtimestamp(
            task_data["last_poll"].timestamp() + config.poll_interval
        )
    
    return PollerInfo(
        poller_id=poller_id,
        status=task_data["status"],
        folder_path=config.folder_path,
        poll_interval=config.poll_interval,
        last_poll=task_data.get("last_poll"),
        next_poll=next_poll,
        files_processed=task_data["files_processed"],
        errors=task_data["errors"][-10:],
        created_at=task_data["created_at"],
    )


@app.delete(
    "/api/v1/pollers/{poller_id}",
    tags=["Pollers"],
    status_code=status.HTTP_204_NO_CONTENT,
)
async def stop_poller(poller_id: str) -> None:
    """
    Stop a running poller task.
    """
    if poller_id not in polling_tasks:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Poller {poller_id} not found"
        )
    
    task_data = polling_tasks[poller_id]
    
    if task_data["status"] == PollerStatus.STOPPED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Poller {poller_id} is already stopped"
        )
    
    # Signal stop
    task_data["stop_event"].set()
    task_data["status"] = PollerStatus.STOPPED
    
    logger.info(f"Stopped poller {poller_id}")
    
    # Optionally remove from tracking after a delay
    # For now, keep it for status checking


# ============================================================================
# Query Endpoints
# ============================================================================

@app.post(
    "/api/v1/query",
    tags=["Query"],
    response_model=QueryResponse,
)
async def query(
    request: QueryRequest,
) -> QueryResponse:
    """
    Query the vector store for similar documents.
    """
    try:
        results = query_vector_store(
            query=request.query,
            table_name=request.table_name,
            top_k=request.top_k,
            filter_metadata=request.filter_metadata,
            embedding_model_name=request.embedding_model_name,
            embedding_device=request.embedding_device,
            db_uri=request.db_uri,
            reranker_type=request.reranker_type,
            reranker_model_name=request.reranker_model_name,
            use_reranker=request.use_reranker,
            search_type=request.search_type,
            mmr_lambda=request.mmr_lambda,
            mmr_fetch_k=request.mmr_fetch_k,
        )
        
        query_results = [
            QueryResult(
                content=result["content"],
                metadata=result.get("metadata", {}),
                score=result.get("score", 0.0),
            )
            for result in results
        ]
        
        return QueryResponse(
            results=query_results,
            query=request.query,
            total_results=len(query_results),
            timestamp=datetime.now(),
        )
    
    except Exception as e:
        logger.error(f"Error querying vector store: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {str(e)}"
        )


# ============================================================================
# Error Handlers
# ============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException) -> JSONResponse:
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            timestamp=datetime.now(),
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception) -> JSONResponse:
    """Handle general exceptions."""
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc) if os.getenv("DEBUG", "false").lower() == "true" else None,
            timestamp=datetime.now(),
        ).model_dump(),
    )


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    
    uvicorn.run(
        "core.server:app",
        host=host,
        port=port,
        reload=os.getenv("DEBUG", "false").lower() == "true",
    )
