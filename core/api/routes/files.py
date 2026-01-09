"""
File ingestion and deletion endpoints for vector store.
"""

import io
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, status
from loguru import logger

from core.api.models.requests import FileIngestionRequest
from core.api.models.responses import FileIngestionResponse
from core.ingestion.vector_store import (
    ingest_files,
    FileDataToAdd,
    FileDataToRemove,
)
from pathlib import Path


router = APIRouter(prefix="/api/v1/files", tags=["Files"])


def get_file_mime_type(filename: str) -> str:
    """Get MIME type from filename."""
    ext = Path(filename).suffix.lower()
    mime_types = {
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".doc": "application/msword",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
    }
    return mime_types.get(ext, "application/octet-stream")


@router.post(
    "",
    response_model=FileIngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_files_endpoint(
    files: list[UploadFile] = File(..., description="Files to ingest"),
    request: FileIngestionRequest = Depends(),
) -> FileIngestionResponse:
    """
    Ingest one or more files into the vector store.
    
    Supports: PDF, TXT, MD, DOC, DOCX, images (with OCR).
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


@router.delete(
    "/{file_id}",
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

