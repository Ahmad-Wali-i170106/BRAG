"""
Query endpoints for vector store and SQL database.
"""

from datetime import datetime

from fastapi import APIRouter, HTTPException, status
from loguru import logger

from core.api.models.requests import VectorQueryRequest, SQLQueryRequest
from core.api.models.responses import VectorQueryResponse, SQLQueryResponse, QueryResult
from core.query.vector import query_vector_store
from core.query.sql import query_with_nl


router = APIRouter(prefix="/api/v1/query", tags=["Query"])


@router.post(
    "/vector",
    response_model=VectorQueryResponse,
)
async def query_vector_endpoint(
    request: VectorQueryRequest,
) -> VectorQueryResponse:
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
        
        return VectorQueryResponse(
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


@router.post(
    "/sql",
    response_model=SQLQueryResponse,
)
async def query_sql_endpoint(
    request: SQLQueryRequest,
) -> SQLQueryResponse:
    """
    Query PostgreSQL database using natural language.
    
    Converts natural language to SQL and executes the query.
    """
    try:
        result = await query_with_nl(
            natural_language_query=request.query,
            table_name=request.table_name,
        )
        
        return SQLQueryResponse(
            results=result.get("results", []),
            sql_query=result.get("sql_query", ""),
            natural_language_query=result.get("natural_language_query", request.query),
            row_count=result.get("row_count", 0),
            columns=result.get("columns", []),
            timestamp=datetime.now(),
        )
    
    except Exception as e:
        logger.error(f"Error querying SQL database: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"SQL query failed: {str(e)}"
        )

