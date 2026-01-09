"""
MCP server entry point.

Starts the MCP server that exposes tools for PostgreSQL, LanceDB, web search, and file writing.
"""

import asyncio
import sys
from loguru import logger

from config.settings import settings
from core.mcp.server import MCPServer, get_available_tools


async def main():
    """Main entry point for MCP server."""
    logger.info("Starting MCP server...")
    
    server = MCPServer()
    
    # Print available tools
    tools = server.list_tools()
    logger.info(f"MCP server initialized with {len(tools)} tools:")
    for tool in tools:
        logger.info(f"  - {tool['name']}: {tool['description']}")
    
    # In a real implementation, you would start the MCP server here
    # This is a placeholder - actual MCP server implementation depends on the MCP SDK
    logger.info("MCP server ready (placeholder implementation)")
    
    # Keep server running
    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down MCP server...")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("MCP server stopped")
        sys.exit(0)

