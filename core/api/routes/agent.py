"""
RAG agent query endpoint.
"""

from datetime import datetime

from fastapi import APIRouter, HTTPException, status
from loguru import logger

from core.api.models.requests import AgentQueryRequest
from core.api.models.responses import AgentQueryResponse
from core.agent.graph import run_agent_query


router = APIRouter(prefix="/api/v1/agent", tags=["Agent"])


@router.post(
    "/query",
    response_model=AgentQueryResponse,
)
async def agent_query_endpoint(
    request: AgentQueryRequest,
) -> AgentQueryResponse:
    """
    Query the RAG agent with a natural language question.
    
    The agent will:
    - Route the query to appropriate data sources (vector store, SQL, web)
    - Retrieve relevant information
    - Synthesize a comprehensive answer
    """
    try:
        result = await run_agent_query(request.query)
        
        return AgentQueryResponse(
            answer=result.get("answer", ""),
            query=result.get("query", request.query),
            sources=result.get("sources", {}),
            sql_query=result.get("sql_query"),
            timestamp=datetime.now(),
        )
    
    except Exception as e:
        logger.error(f"Error processing agent query: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent query failed: {str(e)}"
        )

