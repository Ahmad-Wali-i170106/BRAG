"""
MCP tool for web search using DuckDuckGo.

Provides rate-limited web search functionality.
"""

import time
from typing import Any
from loguru import logger

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None

# Rate limiting
_last_search_time = 0
_min_search_interval = 1.0  # Minimum seconds between searches


async def web_search_tool(
    query: str,
    max_results: int = 5,
) -> dict[str, Any]:
    """
    Perform web search using DuckDuckGo.
    
    Args:
        query: Search query
        max_results: Maximum number of results to return
        
    Returns:
        Dictionary with search results
    """
    global _last_search_time
    
    if DDGS is None:
        return {
            "error": "duckduckgo-search package not installed",
            "results": [],
        }
    
    # Rate limiting
    current_time = time.time()
    time_since_last = current_time - _last_search_time
    if time_since_last < _min_search_interval:
        await asyncio.sleep(_min_search_interval - time_since_last)
    
    try:
        with DDGS() as ddgs:
            results = []
            for result in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": result.get("title", ""),
                    "url": result.get("href", ""),
                    "snippet": result.get("body", ""),
                })
                if len(results) >= max_results:
                    break
        
        _last_search_time = time.time()
        
        return {
            "results": results,
            "count": len(results),
            "query": query,
        }
    except Exception as e:
        logger.error(f"Error performing web search: {e}")
        return {
            "error": str(e),
            "results": [],
        }


# Import asyncio for sleep
import asyncio

# Tool definitions for MCP
WEB_SEARCH_TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web using DuckDuckGo (rate-limited)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results (default: 5)",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
]

