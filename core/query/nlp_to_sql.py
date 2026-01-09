"""
Natural language to SQL conversion using LLM.

Converts user queries to SQL with schema awareness and read-only enforcement.
"""

import re
from typing import Optional, Any
from loguru import logger

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config.settings import settings


def get_llm():
    """Get LLM instance based on available API keys."""
    if settings.openai_api_key:
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            api_key=settings.openai_api_key,
        )
    elif settings.anthropic_api_key:
        return ChatAnthropic(
            model="claude-3-5-sonnet-20241022",
            temperature=0,
            api_key=settings.anthropic_api_key,
        )
    else:
        raise ValueError("No LLM API key configured (OPENAI_API_KEY or ANTHROPIC_API_KEY)")


def validate_sql_query(sql: str) -> tuple[bool, Optional[str]]:
    """
    Validate SQL query to ensure it's read-only.
    
    Args:
        sql: SQL query string
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    sql_upper = sql.upper().strip()
    
    # Check for dangerous keywords
    dangerous_keywords = [
        "DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE",
        "GRANT", "REVOKE", "EXEC", "EXECUTE", "CALL",
    ]
    
    for keyword in dangerous_keywords:
        if keyword in sql_upper:
            return False, f"Query contains forbidden keyword: {keyword}"
    
    # Must start with SELECT
    if not sql_upper.startswith("SELECT"):
        return False, "Query must be a SELECT statement"
    
    return True, None


async def convert_nl_to_sql(
    natural_language_query: str,
    schema_info: dict[str, Any],
    table_name: Optional[str] = None,
) -> str:
    """
    Convert natural language query to SQL.
    
    Args:
        natural_language_query: User's natural language question
        schema_info: Dictionary with schema information (tables, columns, types)
        table_name: Optional specific table name to query
        
    Returns:
        SQL SELECT query string
    """
    llm = get_llm()
    
    # Build schema description
    schema_description = "Available tables and columns:\n"
    if isinstance(schema_info, dict):
        if "tables" in schema_info:
            for table in schema_info["tables"]:
                schema_description += f"\nTable: {table['name']}\n"
                for col in table.get("columns", []):
                    col_type = col.get("data_type", "unknown")
                    nullable = "nullable" if col.get("is_nullable") == "YES" else "not null"
                    schema_description += f"  - {col['column_name']} ({col_type}, {nullable})\n"
        elif table_name and "columns" in schema_info:
            schema_description += f"\nTable: {table_name}\n"
            for col in schema_info["columns"]:
                col_type = col.get("data_type", "unknown")
                nullable = "nullable" if col.get("is_nullable") == "YES" else "not null"
                schema_description += f"  - {col['column_name']} ({col_type}, {nullable})\n"
    
    # Create prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a SQL expert. Convert natural language queries to PostgreSQL SELECT statements.

Rules:
1. Only generate SELECT queries (read-only)
2. Use proper PostgreSQL syntax
3. Use table and column names exactly as provided in the schema
4. Use appropriate JOINs when querying multiple tables
5. Return ONLY the SQL query, no explanations or markdown
6. Use parameterized queries with $1, $2, etc. for values if needed

Schema information:
{schema}

User query: {query}

Generate the SQL query:"""),
        ("user", "{query}"),
    ])
    
    # Generate SQL
    chain = prompt | llm | StrOutputParser()
    
    try:
        sql = await chain.ainvoke({
            "schema": schema_description,
            "query": natural_language_query,
        })
        
        # Clean up SQL (remove markdown code blocks if present)
        sql = sql.strip()
        if sql.startswith("```"):
            sql = re.sub(r"^```sql?\n", "", sql)
            sql = re.sub(r"\n```$", "", sql)
        sql = sql.strip()
        
        # Validate SQL
        is_valid, error = validate_sql_query(sql)
        if not is_valid:
            raise ValueError(f"Generated invalid SQL: {error}")
        
        return sql
    
    except Exception as e:
        logger.error(f"Failed to convert NL to SQL: {e}")
        raise


async def get_schema_info(
    db,
    table_name: Optional[str] = None,
) -> dict[str, Any]:
    """
    Get schema information for database or specific table.
    
    Args:
        db: Database connection
        table_name: Optional specific table name
        
    Returns:
        Dictionary with schema information
    """
    if table_name:
        # Get schema for specific table
        columns = await db.describe_table(table_name)
        return {
            "table_name": table_name,
            "columns": columns,
        }
    else:
        # Get schema for all tables
        tables = await db.list_tables()
        schema_info = {"tables": []}
        
        for table in tables:
            columns = await db.describe_table(table)
            schema_info["tables"].append({
                "name": table,
                "columns": columns,
            })
        
        return schema_info

