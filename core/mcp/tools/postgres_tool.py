"""
MCP tool for PostgreSQL read-only queries.

Provides tools for listing tables, describing schemas, and executing SELECT queries.
"""

from typing import Any
from loguru import logger

from core.database.postgres import get_db


async def list_tables_tool() -> dict[str, Any]:
    """
    List all tables in the PostgreSQL database.
    
    Returns:
        Dictionary with list of table names
    """
    try:
        db = await get_db()
        tables = await db.list_tables()
        return {
            "tables": tables,
            "count": len(tables),
        }
    except Exception as e:
        logger.error(f"Error listing tables: {e}")
        return {"error": str(e), "tables": []}


async def describe_table_tool(table_name: str) -> dict[str, Any]:
    """
    Describe the schema of a specific table.
    
    Args:
        table_name: Name of the table
        
    Returns:
        Dictionary with table schema information
    """
    try:
        db = await get_db()
        
        # Validate table name
        if not table_name.replace("_", "").replace("-", "").isalnum():
            return {"error": "Invalid table name"}
        
        columns = await db.describe_table(table_name)
        return {
            "table_name": table_name,
            "columns": columns,
            "column_count": len(columns),
        }
    except Exception as e:
        logger.error(f"Error describing table {table_name}: {e}")
        return {"error": str(e)}


async def execute_query_tool(sql_query: str) -> dict[str, Any]:
    """
    Execute a read-only SQL query.
    
    Args:
        sql_query: SQL SELECT query string
        
    Returns:
        Dictionary with query results
    """
    try:
        db = await get_db()
        
        # Validate query is read-only
        sql_upper = sql_query.upper().strip()
        dangerous_keywords = [
            "DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE",
            "GRANT", "REVOKE", "EXEC", "EXECUTE", "CALL",
        ]
        
        for keyword in dangerous_keywords:
            if keyword in sql_upper:
                return {"error": f"Query contains forbidden keyword: {keyword}"}
        
        if not sql_upper.startswith("SELECT"):
            return {"error": "Query must be a SELECT statement"}
        
        # Execute query
        results = await db.fetch(sql_query)
        
        return {
            "results": results,
            "row_count": len(results),
            "columns": list(results[0].keys()) if results else [],
        }
    except Exception as e:
        logger.error(f"Error executing query: {e}")
        return {"error": str(e)}


# Tool definitions for MCP
POSTGRES_TOOLS = [
    {
        "name": "postgres_list_tables",
        "description": "List all tables in the PostgreSQL database",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "postgres_describe_table",
        "description": "Get schema information for a specific table",
        "inputSchema": {
            "type": "object",
            "properties": {
                "table_name": {
                    "type": "string",
                    "description": "Name of the table to describe",
                },
            },
            "required": ["table_name"],
        },
    },
    {
        "name": "postgres_execute_query",
        "description": "Execute a read-only SELECT query on PostgreSQL",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sql_query": {
                    "type": "string",
                    "description": "SQL SELECT query to execute",
                },
            },
            "required": ["sql_query"],
        },
    },
]

