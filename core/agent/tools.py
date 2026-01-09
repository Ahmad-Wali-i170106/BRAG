"""
Tool wrappers for LangGraph agent.

Wraps MCP tools for use with LangGraph.
"""

from typing import Any
from langchain_core.tools import tool

from core.mcp.server import MCPServer


# Global MCP server instance
_mcp_server: MCPServer | None = None


def get_mcp_server() -> MCPServer:
    """Get or create MCP server instance."""
    global _mcp_server
    if _mcp_server is None:
        _mcp_server = MCPServer()
    return _mcp_server


@tool
async def postgres_list_tables() -> str:
    """List all tables in PostgreSQL database."""
    server = get_mcp_server()
    result = await server.call_tool("postgres_list_tables", {})
    return str(result)


@tool
async def postgres_describe_table(table_name: str) -> str:
    """Get schema information for a PostgreSQL table."""
    server = get_mcp_server()
    result = await server.call_tool("postgres_describe_table", {"table_name": table_name})
    return str(result)


@tool
async def postgres_execute_query(sql_query: str) -> str:
    """Execute a read-only SELECT query on PostgreSQL."""
    server = get_mcp_server()
    result = await server.call_tool("postgres_execute_query", {"sql_query": sql_query})
    return str(result)


@tool
async def lancedb_list_tables() -> str:
    """List all tables in LanceDB vector store."""
    server = get_mcp_server()
    result = await server.call_tool("lancedb_list_tables", {})
    return str(result)


@tool
async def lancedb_query(
    query: str,
    table_name: str = "documents",
    top_k: int = 5,
    filter_metadata: dict | None = None,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    db_uri: str | None = None,
    reranker_type: str = "cross_encoder",
    reranker_model_name: str | None = None,
    use_reranker: bool = True,
    search_type: str = "similarity",
    mmr_lambda: float = 0.5,
    mmr_fetch_k: int | None = None,
) -> str:
    """Perform semantic search in LanceDB vector store with configurable options."""
    server = get_mcp_server()
    result = await server.call_tool(
        "lancedb_query",
        {
            "query": query,
            "table_name": table_name,
            "top_k": top_k,
            "filter_metadata": filter_metadata,
            "embedding_model_name": embedding_model_name,
            "embedding_device": "cpu",
            "db_uri": db_uri,
            "reranker_type": reranker_type,
            "reranker_model_name": reranker_model_name,
            "use_reranker": use_reranker,
            "search_type": search_type,
            "mmr_lambda": mmr_lambda,
            "mmr_fetch_k": mmr_fetch_k,
        }
    )
    return str(result)


@tool
async def web_search(query: str, max_results: int = 5) -> str:
    """Search the web using DuckDuckGo (rate-limited)."""
    server = get_mcp_server()
    result = await server.call_tool("web_search", {"query": query, "max_results": max_results})
    return str(result)


@tool
async def write_file(file_path: str, content: str) -> str:
    """Write text content to a file in the output directory."""
    server = get_mcp_server()
    result = await server.call_tool("write_file", {"file_path": file_path, "content": content})
    return str(result)


def get_agent_tools() -> list:
    """Get all tools for the agent."""
    return [
        postgres_list_tables,
        postgres_describe_table,
        postgres_execute_query,
        lancedb_list_tables,
        lancedb_query,
        web_search,
        write_file,
    ]

