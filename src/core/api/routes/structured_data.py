"""
Structured data ingestion and deletion endpoints for PostgreSQL.
"""

import io
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, status, Query
from loguru import logger

from core.api.models.requests import (
    StructuredDataIngestionRequest,
    StructuredDataDeletionRequest,
)
from core.api.models.responses import (
    StructuredDataIngestionResponse,
    StructuredDataDeletionResponse,
)
from core.ingestion.structured_data import ingest_structured_data, delete_structured_data
from core.api.dependencies import get_postgres_db
from core.database.postgres import PostgreSQLConnection


router = APIRouter(prefix="/api/v1/structured-data", tags=["Structured Data"])


@router.post(
    "",
    response_model=StructuredDataIngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_structured_data_endpoint(
    file: UploadFile = File(..., description="CSV or Excel file to ingest"),
    table_name: str = Query(..., description="Name of the table to create/update"),
    explicit_schema: dict | None = Query(
        default=None, description="Explicit schema definition (JSON string)"
    ),
    if_exists: str = Query(
        default="replace", description="What to do if table exists (replace, append, fail)"
    ),
    batch_size: int = Query(default=1000, ge=1, le=10000, description="Batch size for insertion"),
    db: PostgreSQLConnection = Depends(get_postgres_db),
) -> StructuredDataIngestionResponse:
    """
    Ingest structured data (CSV/Excel) into PostgreSQL.
    
    Supports auto-schema inference or explicit schema definition.
    """
    try:
        # Validate file type
        file_ext = Path(file.filename or "").suffix.lower()
        if file_ext not in [".csv", ".xlsx", ".xls"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type: {file_ext}. Supported: .csv, .xlsx, .xls"
            )
        
        # Read file content
        content_bytes = await file.read()
        if len(content_bytes) > 100 * 1024 * 1024:  # 100MB limit
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="File exceeds 100MB limit"
            )
        
        # Ingest data
        result = await ingest_structured_data(
            file_content=content_bytes,
            table_name=table_name,
            file_extension=file_ext,
            db=db,
            explicit_schema=explicit_schema,
            if_exists=if_exists,
            batch_size=batch_size,
        )
        
        logger.info(
            f"Ingested {result['inserted_rows']} rows into table {table_name}"
        )
        
        return StructuredDataIngestionResponse(
            message="Structured data ingested successfully",
            table_name=result["table_name"],
            total_rows=result["total_rows"],
            inserted_rows=result["inserted_rows"],
            columns=result["columns"],
            timestamp=datetime.now(),
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error ingesting structured data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest structured data: {str(e)}"
        )


@router.delete(
    "/{table_name}",
    response_model=StructuredDataDeletionResponse,
)
async def delete_structured_data_endpoint(
    table_name: str,
    condition: str | None = Query(
        default=None, description="Optional WHERE condition (use with caution)"
    ),
    db: PostgreSQLConnection = Depends(get_postgres_db),
) -> StructuredDataDeletionResponse:
    """
    Delete rows from a PostgreSQL table.
    
    Optionally specify a WHERE condition to delete specific rows.
    """
    try:
        rows_deleted = await delete_structured_data(
            table_name=table_name,
            condition=condition,
            db=db,
        )
        
        logger.info(f"Deleted {rows_deleted} rows from table {table_name}")
        
        return StructuredDataDeletionResponse(
            message="Rows deleted successfully",
            table_name=table_name,
            rows_deleted=rows_deleted,
            timestamp=datetime.now(),
        )
    
    except Exception as e:
        logger.error(f"Error deleting structured data: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete structured data: {str(e)}"
        )

