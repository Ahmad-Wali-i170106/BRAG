"""
MCP tool for LanceDB vector store queries.

Provides tools for listing tables and performing semantic searches.
"""

from typing import Any, Optional, Literal
from loguru import logger

from core.database.lancedb import get_lancedb
from core.query.vector import query_vector_store
from config.settings import settings

async def list_tables_tool() -> dict[str, Any]:
    """
    List all tables in the LanceDB database.
    
    Returns:
        Dictionary with list of table names
    """
    try:
        lancedb = get_lancedb()
        tables = lancedb.list_tables()
        return {
            "tables": tables,
            "count": len(tables),
        }
    except Exception as e:
        logger.error(f"Error listing LanceDB tables: {e}")
        return {"error": str(e), "tables": []}


async def query_vector_store_tool(
    query: str,
    table_name: str = "documents",
    top_k: int = 5,
    filter_metadata: Optional[dict[str, Any]] = None,
    embedding_model_name: str = settings.default_embedding_model,
    embedding_device: str = settings.default_embedding_device,
    db_uri: Optional[str] = None,
    reranker_type: Literal["cross_encoder", "cohere", "none"] = "cross_encoder",
    reranker_model_name: Optional[str] = None,
    use_reranker: bool = True,
    search_type: Literal["similarity", "mmr", "hybrid"] = "similarity",
    mmr_lambda: float = 0.5,
    mmr_fetch_k: Optional[int] = None,
) -> dict[str, Any]:
    """
    Perform semantic search in LanceDB vector store.
    
    Args:
        query: Natural language search query
        table_name: Name of the table to search
        top_k: Number of results to return
        filter_metadata: Optional metadata filters
        embedding_model_name: Name of the embedding model
        embedding_device: Device to run embeddings on ("cpu" or "cuda")
        db_uri: LanceDB URI (uses env var if not provided)
        reranker_type: Type of reranker to use ("cross_encoder", "cohere", or "none")
        reranker_model_name: Model name for cross-encoder reranker
        use_reranker: Whether to use reranking
        search_type: Type of search ("similarity", "mmr", or "hybrid")
        mmr_lambda: Lambda parameter for MMR (0-1, default 0.5)
        mmr_fetch_k: Number of documents to fetch for MMR (default: top_k * 3)
        
    Returns:
        Dictionary with search results
    """
    try:
        results = query_vector_store(
            query=query,
            table_name=table_name,
            top_k=top_k,
            filter_metadata=filter_metadata,
            embedding_model_name=embedding_model_name,
            embedding_device=embedding_device,
            db_uri=db_uri,
            reranker_type=reranker_type,
            reranker_model_name=reranker_model_name,
            use_reranker=use_reranker,
            search_type=search_type,
            mmr_lambda=mmr_lambda,
            mmr_fetch_k=mmr_fetch_k,
        )
        
        return {
            "results": results,
            "count": len(results),
            "query": query,
        }
    except Exception as e:
        logger.error(f"Error querying vector store: {e}")
        return {"error": str(e), "results": []}


# Tool definitions for MCP
LANCEDB_TOOLS = [
    {
        "name": "lancedb_list_tables",
        "description": "List all tables in the LanceDB vector store",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "lancedb_query",
        "description": "Perform semantic search in LanceDB vector store with configurable options",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query",
                },
                "table_name": {
                    "type": "string",
                    "description": "Name of the table to search (default: documents)",
                    "default": "documents",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return (default: 5, max: 100)",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 100,
                },
                "filter_metadata": {
                    "type": "object",
                    "description": "Optional metadata filters",
                },
                "embedding_model_name": {
                    "type": "string",
                    "description": "Name of the embedding model (default: sentence-transformers/all-MiniLM-L6-v2)",
                    "default": "sentence-transformers/all-MiniLM-L6-v2",
                },
                "embedding_device": {
                    "type": "string",
                    "enum": ["cpu", "cuda"],
                    "description": "Device to run embeddings on (default: cpu)",
                    "default": "cpu",
                },
                "db_uri": {
                    "type": "string",
                    "description": "LanceDB URI (uses env var if not provided)",
                },
                "reranker_type": {
                    "type": "string",
                    "enum": ["cross_encoder", "cohere", "none"],
                    "description": "Type of reranker to use (default: cross_encoder)",
                    "default": "cross_encoder",
                },
                "reranker_model_name": {
                    "type": "string",
                    "description": "Model name for cross-encoder reranker (optional)",
                },
                "use_reranker": {
                    "type": "boolean",
                    "description": "Whether to use reranking (default: true)",
                    "default": True,
                },
                "search_type": {
                    "type": "string",
                    "enum": ["similarity", "mmr", "hybrid"],
                    "description": "Type of search: similarity (default), mmr (diverse), or hybrid",
                    "default": "similarity",
                },
                "mmr_lambda": {
                    "type": "number",
                    "description": "MMR lambda parameter: 0=more diversity, 1=more relevance (default: 0.5)",
                    "default": 0.5,
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "mmr_fetch_k": {
                    "type": "integer",
                    "description": "Number of documents to fetch for MMR before applying diversity (default: top_k * 3)",
                    "minimum": 1,
                    "maximum": 100,
                },
            },
            "required": ["query"],
        },
    },
]

