"""
MCP server implementation.

Exposes read-only tools for PostgreSQL, LanceDB, web search, and file writing.
"""

import asyncio
from typing import Any
from loguru import logger

from core.mcp.tools.postgres_tool import (
    list_tables_tool as postgres_list_tables,
    describe_table_tool as postgres_describe_table,
    execute_query_tool as postgres_execute_query,
    POSTGRES_TOOLS,
)
from core.mcp.tools.lancedb_tool import (
    list_tables_tool as lancedb_list_tables,
    query_vector_store_tool as lancedb_query,
    LANCEDB_TOOLS,
)
from core.mcp.tools.web_search_tool import (
    web_search_tool,
    WEB_SEARCH_TOOLS,
)
from core.mcp.tools.file_write_tool import (
    write_file_tool,
    FILE_WRITE_TOOLS,
)


# Combine all tools
ALL_TOOLS = POSTGRES_TOOLS + LANCEDB_TOOLS + WEB_SEARCH_TOOLS + FILE_WRITE_TOOLS


async def handle_tool_call(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """
    Handle a tool call from MCP client.
    
    Args:
        tool_name: Name of the tool to call
        arguments: Tool arguments
        
    Returns:
        Tool execution result
    """
    try:
        # Route to appropriate tool
        if tool_name == "postgres_list_tables":
            return await postgres_list_tables()
        
        elif tool_name == "postgres_describe_table":
            return await postgres_describe_table(arguments.get("table_name", ""))
        
        elif tool_name == "postgres_execute_query":
            return await postgres_execute_query(arguments.get("sql_query", ""))
        
        elif tool_name == "lancedb_list_tables":
            return await lancedb_list_tables()
        
        elif tool_name == "lancedb_query":
            return await lancedb_query(
                query=arguments.get("query", ""),
                table_name=arguments.get("table_name", "documents"),
                top_k=arguments.get("top_k", 5),
                filter_metadata=arguments.get("filter_metadata"),
                embedding_model_name=arguments.get("embedding_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
                embedding_device=arguments.get("embedding_device", "cpu"),
                db_uri=arguments.get("db_uri"),
                reranker_type=arguments.get("reranker_type", "cross_encoder"),
                reranker_model_name=arguments.get("reranker_model_name"),
                use_reranker=arguments.get("use_reranker", True),
                search_type=arguments.get("search_type", "similarity"),
                mmr_lambda=arguments.get("mmr_lambda", 0.5),
                mmr_fetch_k=arguments.get("mmr_fetch_k"),
            )
        
        elif tool_name == "web_search":
            return await web_search_tool(
                query=arguments.get("query", ""),
                max_results=arguments.get("max_results", 5),
            )
        
        elif tool_name == "write_file":
            return await write_file_tool(
                file_path=arguments.get("file_path", ""),
                content=arguments.get("content", ""),
                create_dirs=arguments.get("create_dirs", True),
            )
        
        else:
            return {"error": f"Unknown tool: {tool_name}"}
    
    except Exception as e:
        logger.error(f"Error executing tool {tool_name}: {e}")
        return {"error": str(e)}


def get_available_tools() -> list[dict[str, Any]]:
    """
    Get list of available tools.
    
    Returns:
        List of tool definitions
    """
    return ALL_TOOLS


class MCPServer:
    """MCP server for exposing tools to RAG agent."""
    
    def __init__(self):
        """Initialize MCP server."""
        self.tools = ALL_TOOLS
        logger.info(f"Initialized MCP server with {len(self.tools)} tools")
    
    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """
        Call a tool by name.
        
        Args:
            tool_name: Name of the tool
            arguments: Tool arguments
            
        Returns:
            Tool execution result
        """
        return await handle_tool_call(tool_name, arguments)
    
    def list_tools(self) -> list[dict[str, Any]]:
        """
        List all available tools.
        
        Returns:
            List of tool definitions
        """
        return self.tools

