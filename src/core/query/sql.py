"""
SQL query execution and result formatting.
"""

from typing import Any, Optional
from loguru import logger

from core.database.postgres import PostgreSQLConnection, get_db
from core.query.nlp_to_sql import convert_nl_to_sql, get_schema_info


async def execute_sql_query(
    sql_query: str,
    db: Optional[PostgreSQLConnection] = None,
) -> dict[str, Any]:
    """
    Execute a SQL query and return results.
    
    Args:
        sql_query: SQL SELECT query string
        db: Optional database connection
        
    Returns:
        Dictionary with results and metadata
    """
    if db is None:
        db = await get_db()
    
    try:
        # Execute query
        results = await db.fetch(sql_query)
        
        return {
            "results": results,
            "row_count": len(results),
            "columns": list(results[0].keys()) if results else [],
        }
    except Exception as e:
        logger.error(f"SQL query execution failed: {e}")
        raise


async def query_with_nl(
    natural_language_query: str,
    table_name: Optional[str] = None,
    db: Optional[PostgreSQLConnection] = None,
) -> dict[str, Any]:
    """
    Execute a natural language query by converting to SQL and executing.
    
    Args:
        natural_language_query: User's natural language question
        table_name: Optional specific table to query
        db: Optional database connection
        
    Returns:
        Dictionary with results, SQL query, and metadata
    """
    if db is None:
        db = await get_db()
    
    # Get schema information
    schema_info = await get_schema_info(db, table_name)
    
    # Convert NL to SQL
    sql_query = await convert_nl_to_sql(
        natural_language_query,
        schema_info,
        table_name,
    )
    
    # Execute SQL
    results = await execute_sql_query(sql_query, db)
    
    return {
        **results,
        "sql_query": sql_query,
        "natural_language_query": natural_language_query,
    }

