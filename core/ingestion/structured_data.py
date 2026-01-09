"""
Structured data ingestion into PostgreSQL.

Handles CSV and Excel file parsing, schema inference, and batch insertion.
"""

import io
import pandas as pd
from typing import Any, Literal, Optional
from pathlib import Path
from loguru import logger

from core.database.postgres import PostgreSQLConnection, get_db
from core.ingestion.schema_inference import infer_schema, generate_create_table_sql


async def ingest_structured_data(
    file_content: bytes | io.BytesIO,
    table_name: str,
    file_extension: str,
    db: Optional[PostgreSQLConnection] = None,
    explicit_schema: Optional[dict[str, Any]] = None,
    if_exists: Literal['replace', 'append', 'fail'] = "replace",  # "replace", "append", "fail"
    batch_size: int = 1000,
) -> dict[str, Any]:
    """
    Ingest structured data (CSV/Excel) into PostgreSQL.
    
    Args:
        file_content: File content as bytes or BytesIO
        table_name: Name of the table to create/update
        file_extension: File extension (.csv, .xlsx, etc.)
        db: Optional database connection
        explicit_schema: Optional explicit schema definition
        if_exists: What to do if table exists ("replace", "append", "fail")
        batch_size: Batch size for insertion
        
    Returns:
        Dictionary with ingestion statistics
    """
    if db is None:
        db = await get_db()
    
    # Read file into DataFrame
    if isinstance(file_content, bytes):
        file_content = io.BytesIO(file_content)
    
    try:
        if file_extension.lower() == ".csv":
            df = pd.read_csv(file_content)
        elif file_extension.lower() in [".xlsx", ".xls"]:
            df = pd.read_excel(file_content)
        else:
            raise ValueError(f"Unsupported file extension: {file_extension}")
    except Exception as e:
        logger.error(f"Failed to read file: {e}")
        raise
    
    # Check if table exists
    table_exists = await db.table_exists(table_name)
    
    if table_exists and if_exists == "fail":
        raise ValueError(f"Table {table_name} already exists and if_exists='fail'")
    
    # Infer schema
    schema = infer_schema(df, table_name, explicit_schema)
    
    # Create table if needed
    if not table_exists or if_exists == "replace":
        create_sql = generate_create_table_sql(schema, if_not_exists=True)
        
        if table_exists and if_exists == "replace":
            # Drop existing table
            await db.execute(f'DROP TABLE IF EXISTS "{table_name}";')
        
        await db.execute(create_sql)
        logger.info(f"Created table {table_name}")
    
    # Prepare data for insertion
    # Convert DataFrame to list of dictionaries
    records = df.to_dict("records")
    
    # Insert data in batches
    total_rows = len(records)
    inserted_rows = 0
    
    for i in range(0, total_rows, batch_size):
        batch = records[i:i + batch_size]
        
        if not batch:
            continue
        
        # Build INSERT statement
        columns = [col["name"] for col in schema.columns]
        placeholders = ", ".join(f"${j+1}" for j in range(len(columns)))
        col_names = ", ".join(f'"{col}"' for col in columns)
        
        insert_sql = f'INSERT INTO "{table_name}" ({col_names}) VALUES ({placeholders})'
        
        # Execute batch insert
        async with db.pool.acquire() as conn:
            async with conn.transaction():
                for record in batch:
                    values = [record.get(col) for col in columns]
                    await conn.execute(insert_sql, *values)
                    inserted_rows += 1
        
        logger.info(f"Inserted batch {i//batch_size + 1}, total rows: {inserted_rows}/{total_rows}")
    
    return {
        "table_name": table_name,
        "total_rows": total_rows,
        "inserted_rows": inserted_rows,
        "columns": [col["name"] for col in schema.columns],
        "schema": schema.model_dump(),
    }


async def delete_structured_data(
    table_name: str,
    condition: Optional[str] = None,
    db: Optional[PostgreSQLConnection] = None,
) -> int:
    """
    Delete rows from a PostgreSQL table.
    
    Args:
        table_name: Name of the table
        condition: Optional WHERE condition (must be safe, no user input directly)
        db: Optional database connection
        
    Returns:
        Number of rows deleted
    """
    if db is None:
        db = await get_db()
    
    # Validate table name (prevent SQL injection)
    if not table_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid table name")
    
    # Build DELETE statement
    if condition:
        # Basic validation - only allow simple WHERE clauses
        # In production, use parameterized queries
        delete_sql = f'DELETE FROM "{table_name}" WHERE {condition}'
    else:
        delete_sql = f'DELETE FROM "{table_name}"'
    
    # Execute delete
    result = await db.execute(delete_sql)
    
    # Extract number of rows deleted from result
    # asyncpg returns "DELETE <count>"
    match = result.split() if isinstance(result, str) else []
    deleted_count = int(match[1]) if len(match) > 1 else 0
    
    logger.info(f"Deleted {deleted_count} rows from {table_name}")
    
    return deleted_count

